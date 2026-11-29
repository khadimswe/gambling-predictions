"""Streamlit demo: `soccer demo` (or `streamlit run src/soccer_predict/demo_app.py`).

Group 5, AI 3642: Khadim Drame (kdrame1) and Ryann Ridgeway (rridgew4).

The page has a sidebar (choose a real match, or any two teams and a date) and a
main area: the two teams' form, tiers and Elo ratings, then every model's
probabilities side by side. All computation lives in demo.py.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from soccer_predict import config, demo, elo, evaluate, plots

st.set_page_config(page_title="Group 5: soccer outcome predictor", layout="wide")


@st.cache_resource(show_spinner="Building features and training models (about 20 seconds)...")
def get_models() -> demo.DemoModels:
    return demo.load_models()


def probability_chart(predictions: dict[str, np.ndarray]) -> plt.Figure:
    """One stacked bar per model: home win, draw, away win (same colors as the report)."""
    plots.apply_style()
    names = list(predictions)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(names) + 0.9))
    left = np.zeros(len(names))
    labels = {"H": "Home win", "D": "Draw", "A": "Away win"}
    for i, outcome in enumerate(evaluate.LABELS):
        widths = np.array([predictions[n][i] for n in names])
        ax.barh(
            names,
            widths,
            left=left,
            color=plots.OUTCOME_COLORS[outcome],
            edgecolor="white",
            linewidth=2,
            height=0.62,
            label=labels[outcome],
        )
        for y, (lo, w) in enumerate(zip(left, widths, strict=True)):
            if w >= 0.07:
                ink = plots.INK if outcome == "D" else "white"
                ax.text(lo + w / 2, y, f"{w:.0%}", ha="center", va="center", fontsize=8, color=ink)
        left += widths
    ax.set_xlim(0, 1)
    ax.set_axisbelow(True)  # grid lines behind the bars
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    fig.tight_layout()
    return fig


def team_card(match: pd.DataFrame, side: str) -> None:
    row = match.iloc[0]
    st.subheader(f"{'Home' if side == 'home' else 'Away'}: {row[f'{side}_team']}")
    a, b = st.columns(2)
    a.metric("Elo rating (before kickoff)", f"{row[f'{side}_elo']:.0f}")
    b.metric("k-means tier", demo.TIER_NAMES[int(row[f"{side}_tier"])])
    st.caption("Soft tier probabilities (Gaussian mixture)")
    for k in (1, 2, 3):
        p = float(row[f"{side}_tier_p{k}"])
        st.progress(p, text=f"P(tier {k}) = {p:.0%}")
    form = {
        "Points per game": row[f"{side}_form_ppg"],
        "Goals for / against": f"{row[f'{side}_form_goals_for']:.1f} / "
        f"{row[f'{side}_form_goals_against']:.1f}",
        "Shots for / against": f"{row[f'{side}_form_shots_for']:.1f} / "
        f"{row[f'{side}_form_shots_against']:.1f}",
        "On target for / against": f"{row[f'{side}_form_sot_for']:.1f} / "
        f"{row[f'{side}_form_sot_against']:.1f}",
        "Corners for / against": f"{row[f'{side}_form_corners_for']:.1f} / "
        f"{row[f'{side}_form_corners_against']:.1f}",
    }
    st.caption("Form: average over the previous 10 matches")
    st.table(
        pd.DataFrame(
            {"value": [f"{v:.2f}" if isinstance(v, float) else v for v in form.values()]},
            index=list(form),
        )
    )


def main() -> None:
    models = get_models()
    feats = models.features

    st.title("Predicting soccer match outcomes")
    st.caption(
        "AI 3642, Group 5: Khadim Drame (kdrame1), data mining: tiers and Elo | "
        "Ryann Ridgeway (rridgew4), machine learning: classifiers. "
        "All models are trained on 2008/09 to 2013/14 only."
    )

    with st.sidebar:
        st.header("Choose a match")
        mode = st.radio("Mode", ["A real match", "Any two teams on a date"])
        codes: list[str] = list(config.LEAGUES)
        league = str(st.selectbox("League", codes, format_func=lambda c: config.LEAGUES[c]))
        seasons = sorted(feats["season"].astype(str).unique())
        season = st.selectbox(
            "Season", seasons, index=len(seasons) - 1, format_func=config.season_label
        )
        in_season = feats[
            (feats["league"] == league) & (feats["season"].astype(str) == season)
        ].sort_values("date")
        if mode == "A real match":
            labels = [demo.fixture_label(r) for _, r in in_season.iterrows()]
            default = next((i for i, lab in enumerate(labels) if "Man City vs Leicester" in lab), 0)
            choice = st.selectbox(
                "Match", range(len(labels)), index=default, format_func=lambda i: labels[i]
            )
            match = in_season.iloc[[choice]].reset_index(drop=True)
        else:
            teams = sorted(set(in_season["home_team"]))
            home = st.selectbox("Home team", teams, index=0)
            away = st.selectbox("Away team", [t for t in teams if t != home], index=0)
            date = st.date_input(
                "Date",
                value=in_season["date"].iloc[len(in_season) // 2].date(),
                min_value=in_season["date"].min().date(),
                max_value=in_season["date"].max().date(),
            )
            match = demo.hypothetical_match(models, league, home, away, pd.Timestamp(date))

    row = match.iloc[0]
    split = row["split"]
    if split == "train":
        st.warning("This match is in the training seasons: the models have seen its result.")

    left, right = st.columns(2)
    with left:
        team_card(match, "home")
    with right:
        team_card(match, "away")

    st.header("What each model predicts")
    predictions = demo.predict_all(models, match)
    if split != "what-if":
        book = demo.bookmaker(models, row["match_id"])
        if book is not None:
            predictions["Bookmaker odds (reference)"] = book
    st.pyplot(probability_chart(predictions), use_container_width=True)
    table = pd.DataFrame(predictions, index=["Home win", "Draw", "Away win"]).T
    table["prediction"] = table.idxmax(axis=1)
    st.dataframe(table.style.format({c: "{:.1%}" for c in table.columns[:3]}))

    if split != "what-if":
        outcome = {"H": "home win", "D": "draw", "A": "away win"}[row["result"]]
        st.info(f"Actual result: {outcome}")

    with st.expander("How the Elo rating turns into this prediction"):
        params = elo.EloParams()
        e = elo.expected_home_score(row["home_elo"], row["away_elo"], params.home_advantage)
        st.markdown(
            f"Expected home score E = 1 / (1 + 10^(({row['away_elo']:.0f} - {row['home_elo']:.0f}"
            f" - {params.home_advantage:.0f}) / 400)) = **{e:.3f}**. "
            f"After the match each team moves by K x G x (S - E) with K = {params.k:.0f}, "
            "S = 1, 0.5 or 0 for a home win, draw or loss, "
            "and G = 1, 1.5 or more for the goal margin."
        )


main()
