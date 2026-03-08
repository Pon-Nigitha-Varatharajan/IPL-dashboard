import streamlit as st
import pandas as pd
import joblib
import shap
import numpy as np
import matplotlib.pyplot as plt
import os

st.set_page_config(page_title="IPL Analytics Suite", layout="centered")

# -----------------------------
# Loaders
# -----------------------------
@st.cache_resource
def load_prematch_model():
    return joblib.load("models/model_rf.pkl")

@st.cache_resource
def load_live_model():
    return joblib.load("models/model_live_xgb.pkl")

@st.cache_data
def load_prematch_data():
    return pd.read_csv("data/processed/prematch_features.csv")

@st.cache_data
def load_live_data():
    return pd.read_csv("data/processed/live_chase_features.csv")
@st.cache_data
def load_balls_data():
    return pd.read_csv("data/processed/balls_cleaned.csv")
@st.cache_data
def load_matches_cleaned():
    df = pd.read_csv("data/processed/matches_cleaned.csv")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["year"] = df["date"].dt.year
    return df

@st.cache_data
def load_balls_cleaned():
    df = pd.read_csv("data/processed/balls_cleaned.csv")
    return df

@st.cache_data
def load_balls_with_year():
    matches = load_matches_cleaned()[["id", "year"]]
    balls = load_balls_cleaned()
    out = balls.merge(matches, on="id", how="left")
    # keep only valid year rows
    out = out.dropna(subset=["year"]).copy()
    out["year"] = out["year"].astype(int)
    return out

prematch_model = load_prematch_model()
prematch_df = load_prematch_data()

live_model = load_live_model()
live_df = load_live_data()

balls_df = load_balls_data()
balls_year_df = load_balls_with_year()

# -----------------------------
# Sidebar Navigation
# -----------------------------
st.sidebar.title("🏏 IPL Analytics Suite")
mode = st.sidebar.radio(
    "Choose Mode",
    ["Pre-Match Predictor", "Live Match Predictor (Chase)", "Analytics (Interactive)"]
)

# ============================================================
# 1) PRE-MATCH PREDICTOR
# ============================================================
if mode == "Pre-Match Predictor":
    st.title("🏏 IPL Pre-Match Win Predictor + Explainability")
    st.write("Predict match winner probability using ML + SHAP explainability.")

    teams = sorted(pd.unique(prematch_df[["team1", "team2"]].values.ravel("K")))
    venues = sorted(prematch_df["venue"].dropna().unique())
    cities = sorted(prematch_df["city"].dropna().unique())
    toss_decisions = ["bat", "field"]

    st.divider()
    st.subheader("Enter Match Details")

    team1 = st.selectbox("Team 1", teams)
    team2 = st.selectbox("Team 2", [t for t in teams if t != team1])

    venue = st.selectbox("Venue", venues)
    toss_winner = st.selectbox("Toss Winner", [team1, team2])
    toss_decision = st.selectbox("Toss Decision", toss_decisions)

    # Build input row (same logic you used)
    toss_winner_is_team1 = 1 if toss_winner == team1 else 0

    team1_win_pct_before = prematch_df[prematch_df["team1"] == team1]["team1_win_pct_before"].mean()
    team2_win_pct_before = prematch_df[prematch_df["team2"] == team2]["team2_win_pct_before"].mean()

    team1_form_last5 = prematch_df[prematch_df["team1"] == team1]["team1_form_last5"].mean()
    team2_form_last5 = prematch_df[prematch_df["team2"] == team2]["team2_form_last5"].mean()

    h2h_mask = (prematch_df["team1"] == team1) & (prematch_df["team2"] == team2)
    h2h_team1_win_pct_before = prematch_df[h2h_mask]["h2h_team1_win_pct_before"].mean()
    if pd.isna(h2h_team1_win_pct_before):
        h2h_team1_win_pct_before = 0.5

    venue_avg_first_innings_score = prematch_df[prematch_df["venue"] == venue]["venue_avg_first_innings_score"].mean()

    win_pct_diff = team1_win_pct_before - team2_win_pct_before
    form_diff = team1_form_last5 - team2_form_last5

    input_row = pd.DataFrame([{
        "team1": team1,
        "team2": team2,
        "venue": venue,
        "toss_winner": toss_winner,
        "toss_decision": toss_decision,
        "toss_winner_is_team1": toss_winner_is_team1,
        "venue_avg_first_innings_score": venue_avg_first_innings_score,
        "team1_win_pct_before": team1_win_pct_before,
        "team2_win_pct_before": team2_win_pct_before,
        "team1_form_last5": team1_form_last5,
        "team2_form_last5": team2_form_last5,
        "h2h_team1_win_pct_before": h2h_team1_win_pct_before,
        "win_pct_diff": win_pct_diff,
        "form_diff": form_diff
    }])

    st.divider()

    if st.button("Predict Pre-Match Win Probability"):
        proba = prematch_model.predict_proba(input_row)[0]
        team1_prob = proba[1]
        team2_prob = proba[0]

        st.subheader("📊 Prediction")
        st.metric(label=f"{team1} Win Probability", value=f"{team1_prob*100:.2f}%")
        st.metric(label=f"{team2} Win Probability", value=f"{team2_prob*100:.2f}%")

        winner = team1 if team1_prob >= 0.5 else team2
        st.success(f"🏆 Predicted Winner: **{winner}**")

        # -----------------------------
        # SHAP Explainability (ONLY after predict)
        # -----------------------------
        st.subheader("🧠 Why this prediction? (SHAP Explanation)")

        preprocessor = prematch_model.named_steps["preprocess"]
        rf_model = prematch_model.named_steps["model"]

        X_transformed = preprocessor.transform(input_row)
        if hasattr(X_transformed, "toarray"):
            X_transformed = X_transformed.toarray()
        X_transformed = X_transformed.astype("float64")

        feature_names = preprocessor.get_feature_names_out()

        explainer = shap.TreeExplainer(rf_model)
        shap_values = explainer.shap_values(X_transformed)

        vals = shap_values.values if hasattr(shap_values, "values") else shap_values
        if isinstance(vals, list):
            vals = vals[1]  # class 1

        vals = np.array(vals)
        vals = np.squeeze(vals)

        # Convert to 1D sv
        if vals.ndim == 2 and vals.shape[1] == 2:
            sv = vals[:, 1]
        elif vals.ndim == 2 and vals.shape[0] == 1:
            sv = vals[0, :]
        elif vals.ndim == 1:
            sv = vals
        elif vals.ndim == 2:
            sv = vals[:, -1]
        else:
            st.error(f"Unexpected SHAP shape: {vals.shape}")
            sv = None

        if sv is not None:
            top_idx = np.argsort(np.abs(sv))[::-1][:15]
            top_df = pd.DataFrame({
                "Feature": feature_names[top_idx].astype(str),
                "Impact_on_Team1Win": sv[top_idx]
            })
            st.write("Top 15 factors (positive helps Team1, negative helps Team2):")
            st.dataframe(top_df, use_container_width=True)

        with st.expander("See raw feature values"):
            st.dataframe(input_row)


# ============================================================
# 2) LIVE MATCH PREDICTOR
# ============================================================
else:
    st.title("⚡ IPL Live Match Win Predictor (Chase)")
    st.write("Predict the chasing team's win probability during the 2nd innings using ball-by-ball trained model.")

    teams = sorted(pd.unique(live_df[["batting_team", "bowling_team"]].values.ravel("K")))
    venues = sorted(live_df["venue"].dropna().unique())
    cities = sorted(live_df["city"].dropna().unique())

    st.divider()
    st.subheader("Enter Live Match State")

    batting_team = st.selectbox("Chasing Team (Batting)", teams)
    bowling_team = st.selectbox("Bowling Team", [t for t in teams if t != batting_team])

    venue = st.selectbox("Venue", venues)

    target = st.number_input("Target (runs to win)", min_value=1, max_value=300, value=160, step=1)
    current_score = st.number_input("Current Score", min_value=0, max_value=300, value=60, step=1)

    overs_completed = st.number_input("Overs Completed (example: 10.2 overs ≈ 10.333)", min_value=0.0, max_value=20.0, value=10.0, step=0.1)
    wickets_fallen = st.number_input("Wickets Fallen", min_value=0, max_value=10, value=2, step=1)

    balls_bowled = int(round(overs_completed * 6))
    balls_bowled = min(max(balls_bowled, 0), 120)

    balls_remaining = 120 - balls_bowled
    wickets_in_hand = 10 - wickets_fallen
    runs_needed = target - current_score

    current_rr = (current_score * 6 / balls_bowled) if balls_bowled > 0 else 0.0
    required_rr = (runs_needed * 6 / balls_remaining) if balls_remaining > 0 else 0.0

    st.divider()

    if st.button("Predict Live Win Probability"):
        X_live = pd.DataFrame([{
            "venue": venue,
            "batting_team": batting_team,
            "bowling_team": bowling_team,
            "target": target,
            "current_score": current_score,
            "runs_needed": runs_needed,
            "balls_remaining": balls_remaining,
            "wickets_in_hand": wickets_in_hand,
            "current_rr": current_rr,
            "required_rr": required_rr
        }])

        win_prob = live_model.predict_proba(X_live)[0][1]

        st.subheader("📊 Live Prediction")
        st.metric("Chasing Team Win Probability", f"{win_prob*100:.2f}%")

        st.write("### Match Situation Summary")
        st.write(f"**Runs Needed:** {runs_needed}")
        st.write(f"**Balls Remaining:** {balls_remaining}")
        st.write(f"**Wickets in Hand:** {wickets_in_hand}")
        st.write(f"**Current RR:** {current_rr:.2f}")
        st.write(f"**Required RR:** {required_rr:.2f}")

        predicted = batting_team if win_prob >= 0.5 else bowling_team
        st.success(f"🏆 Predicted Winner (if match continues similarly): **{predicted}**")

        with st.expander("See model input row"):
            st.dataframe(X_live)
# ============================================================
# 3) ANALYTICS (INTERACTIVE)
# ============================================================
if mode == "Analytics (Interactive)":
    import matplotlib.pyplot as plt

    st.title("📈 IPL Interactive Analytics (Year-wise)")

    data = balls_year_df.copy()

    # Phase filter
    st.sidebar.subheader("Filters")
    phase = st.sidebar.selectbox("Phase", ["All Overs", "Powerplay (0-5)", "Middle (6-15)", "Death (16-19)"])

    if phase == "Powerplay (0-5)":
        data = data[data["over"] < 6]
    elif phase == "Middle (6-15)":
        data = data[(data["over"] >= 6) & (data["over"] <= 15)]
    elif phase == "Death (16-19)":
        data = data[(data["over"] >= 16) & (data["over"] <= 19)]

    # Choose analysis type
    analysis_type = st.radio("Choose Analysis", ["Player Year-wise", "Team Year-wise"], horizontal=True)

    # -------------------------
    # Player Year-wise
    # -------------------------
    if analysis_type == "Player Year-wise":
        st.subheader("🏏 Player Performance Over Years")

        batters = sorted(data["batsman"].dropna().unique())
        bowlers = sorted(data["bowler"].dropna().unique())

        player_mode = st.selectbox("Player Role", ["Batting", "Bowling"])

        if player_mode == "Batting":
            player = st.selectbox("Select Batsman", batters)

            dfp = data[data["batsman"] == player].copy()

            # Year-wise Batting
            year_runs = dfp.groupby("year")["total_runs"].sum()
            year_balls = dfp.groupby("year").size()
            year_sr = (year_runs / year_balls) * 100

            fig = plt.figure()
            plt.plot(year_runs.index, year_runs.values)
            plt.title(f"{player} - Runs per Year ({phase})")
            plt.xlabel("Year")
            plt.ylabel("Runs")
            st.pyplot(fig, clear_figure=True)

            fig = plt.figure()
            plt.plot(year_sr.index, year_sr.values)
            plt.title(f"{player} - Strike Rate per Year ({phase})")
            plt.xlabel("Year")
            plt.ylabel("Strike Rate")
            st.pyplot(fig, clear_figure=True)

            st.dataframe(pd.DataFrame({
                "Year": year_runs.index,
                "Runs": year_runs.values,
                "Balls": year_balls.values,
                "Strike Rate": year_sr.values
            }), use_container_width=True)

        else:
            player = st.selectbox("Select Bowler", bowlers)

            dfp = data[data["bowler"] == player].copy()

            # Year-wise Bowling
            # economy = runs conceded / overs
            year_runs_conceded = dfp.groupby("year")["total_runs"].sum()
            year_balls = dfp.groupby("year").size()
            year_overs = year_balls / 6.0
            year_econ = year_runs_conceded / year_overs

            # wickets
            if "is_wicket" in dfp.columns:
                year_wkts = dfp.groupby("year")["is_wicket"].sum()
            else:
                year_wkts = dfp.groupby("year").size() * 0

            fig = plt.figure()
            plt.plot(year_econ.index, year_econ.values)
            plt.title(f"{player} - Economy per Year ({phase})")
            plt.xlabel("Year")
            plt.ylabel("Economy")
            st.pyplot(fig, clear_figure=True)

            fig = plt.figure()
            plt.plot(year_wkts.index, year_wkts.values)
            plt.title(f"{player} - Wickets per Year ({phase})")
            plt.xlabel("Year")
            plt.ylabel("Wickets")
            st.pyplot(fig, clear_figure=True)

            st.dataframe(pd.DataFrame({
                "Year": year_runs_conceded.index,
                "Runs Conceded": year_runs_conceded.values,
                "Overs": year_overs.values,
                "Economy": year_econ.values,
                "Wickets": year_wkts.values
            }), use_container_width=True)

    # -------------------------
    # Team Year-wise
    # -------------------------
    else:
        st.subheader("🏆 Team Performance Over Years")

        teams = sorted(data["batting_team"].dropna().unique())
        team = st.selectbox("Select Team", teams)

        team_mode = st.selectbox("Metric Type", ["Batting", "Bowling"])

        if team_mode == "Batting":
            dft = data[data["batting_team"] == team].copy()

            year_runs = dft.groupby("year")["total_runs"].sum()
            year_balls = dft.groupby("year").size()
            year_rr = (year_runs * 6) / year_balls  # run rate

            fig = plt.figure()
            plt.plot(year_runs.index, year_runs.values)
            plt.title(f"{team} - Total Runs per Year ({phase})")
            plt.xlabel("Year")
            plt.ylabel("Runs")
            st.pyplot(fig, clear_figure=True)

            fig = plt.figure()
            plt.plot(year_rr.index, year_rr.values)
            plt.title(f"{team} - Run Rate per Year ({phase})")
            plt.xlabel("Year")
            plt.ylabel("Run Rate")
            st.pyplot(fig, clear_figure=True)

            st.dataframe(pd.DataFrame({
                "Year": year_runs.index,
                "Runs": year_runs.values,
                "Balls": year_balls.values,
                "Run Rate": year_rr.values
            }), use_container_width=True)

        else:
            dft = data[data["bowling_team"] == team].copy()

            year_runs_conceded = dft.groupby("year")["total_runs"].sum()
            year_balls = dft.groupby("year").size()
            year_overs = year_balls / 6.0
            year_econ = year_runs_conceded / year_overs

            if "is_wicket" in dft.columns:
                year_wkts = dft.groupby("year")["is_wicket"].sum()
            else:
                year_wkts = dft.groupby("year").size() * 0

            fig = plt.figure()
            plt.plot(year_econ.index, year_econ.values)
            plt.title(f"{team} - Economy per Year ({phase})")
            plt.xlabel("Year")
            plt.ylabel("Economy")
            st.pyplot(fig, clear_figure=True)

            fig = plt.figure()
            plt.plot(year_wkts.index, year_wkts.values)
            plt.title(f"{team} - Wickets per Year ({phase})")
            plt.xlabel("Year")
            plt.ylabel("Wickets")
            st.pyplot(fig, clear_figure=True)

            st.dataframe(pd.DataFrame({
                "Year": year_runs_conceded.index,
                "Runs Conceded": year_runs_conceded.values,
                "Overs": year_overs.values,
                "Economy": year_econ.values,
                "Wickets": year_wkts.values
            }), use_container_width=True)