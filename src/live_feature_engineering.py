import os
import numpy as np
import pandas as pd


def compute_innings_total(balls: pd.DataFrame, inning: int) -> pd.DataFrame:
    """Return total runs per match for a given inning."""
    totals = (
        balls[balls["inning"] == inning]
        .groupby("id")["total_runs"]
        .sum()
        .reset_index()
        .rename(columns={"total_runs": f"innings{inning}_runs"})
    )
    return totals


def build_live_chase_dataset(matches: pd.DataFrame, balls: pd.DataFrame) -> pd.DataFrame:
    # Basic cleaning + sort
    matches = matches.copy()
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")

    balls = balls.copy()
    balls = balls.sort_values(["id", "inning", "over", "ball"]).reset_index(drop=True)

    # Keep only normal innings 1 and 2 (ignore super overs etc.)
    balls = balls[balls["inning"].isin([1, 2])].copy()

    # Compute 1st innings totals => target
    inn1 = compute_innings_total(balls, inning=1)
    inn1["target"] = inn1["innings1_runs"] + 1

    # Second innings ball-by-ball only (chase)
    chase = balls[balls["inning"] == 2].copy()

    # Identify chasing team per match (batting_team in inning 2)
    chasing_team = (
        chase.groupby("id")["batting_team"]
        .first()
        .reset_index()
        .rename(columns={"batting_team": "chasing_team"})
    )

    # Merge match metadata
    base = matches[["id", "date", "venue", "city", "winner"]].copy()
    chase = chase.merge(base, on="id", how="left")
    chase = chase.merge(inn1[["id", "target"]], on="id", how="left")
    chase = chase.merge(chasing_team, on="id", how="left")

    # Label: did chasing team win?
    chase["chasing_team_wins"] = (chase["winner"] == chase["chasing_team"]).astype(int)

    # Ball number (assume over is 0-based in this dataset; ball is 1..6)
    chase["ball_number"] = chase["over"] * 6 + chase["ball"]  # 1..120 typically
    chase["balls_remaining"] = 120 - chase["ball_number"]

    # Cumulative score in chase innings
    chase["current_score"] = chase.groupby("id")["total_runs"].cumsum()

    # Wickets fallen (use is_wicket)
    chase["wickets_fallen"] = chase.groupby("id")["is_wicket"].cumsum()
    chase["wickets_in_hand"] = 10 - chase["wickets_fallen"]

    # Runs needed
    chase["runs_needed"] = chase["target"] - chase["current_score"]

    # Rates (avoid divide by 0)
    chase["current_rr"] = np.where(
        chase["ball_number"] > 0,
        (chase["current_score"] * 6) / chase["ball_number"],
        0.0
    )

    chase["required_rr"] = np.where(
        chase["balls_remaining"] > 0,
        (chase["runs_needed"] * 6) / chase["balls_remaining"],
        0.0
    )

    # Keep only meaningful in-play balls:
    # - balls_remaining >= 0
    # - wickets_in_hand >= 0
    chase = chase[
        (chase["balls_remaining"] >= 0) &
        (chase["wickets_in_hand"] >= 0)
    ].copy()

    # Select model columns
    out = chase[[
        "id", "date", "venue", "city",
        "batting_team", "bowling_team",
        "target", "current_score", "runs_needed",
        "balls_remaining", "wickets_in_hand",
        "current_rr", "required_rr",
        "chasing_team_wins"
    ]].copy()

    # Optional: clip extreme values
    out["runs_needed"] = out["runs_needed"].clip(lower=-50, upper=300)
    out["required_rr"] = out["required_rr"].clip(lower=-10, upper=50)
    out["current_rr"] = out["current_rr"].clip(lower=0, upper=50)

    return out


def main():
    matches_path = "data/processed/matches_cleaned.csv"
    balls_path = "data/processed/balls_cleaned.csv"
    out_path = "data/processed/live_chase_features.csv"

    matches = pd.read_csv(matches_path)
    balls = pd.read_csv(balls_path)

    live_df = build_live_chase_dataset(matches, balls)

    os.makedirs("data/processed", exist_ok=True)
    live_df.to_csv(out_path, index=False)

    print("✅ Saved:", out_path)
    print("Live dataset shape:", live_df.shape)
    print(live_df.head(3))


if __name__ == "__main__":
    main()