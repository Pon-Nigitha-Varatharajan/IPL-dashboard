# src/analysis_plots.py
# Run: python src/analysis_plots.py
# Output: PNG plots saved in reports/plots/

import os
import pandas as pd
import matplotlib.pyplot as plt

BALLS_PATH = "data/processed/balls_cleaned.csv"
OUT_DIR = "reports/plots"


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_plot(filename: str):
    ensure_dir(OUT_DIR)
    out_path = os.path.join(OUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"✅ Saved: {out_path}")


def load_balls():
    balls = pd.read_csv(BALLS_PATH)
    # sort for cumulative ops if needed later
    balls = balls.sort_values(["id", "inning", "over", "ball"]).reset_index(drop=True)
    return balls


def over_wise_avg_runs(balls: pd.DataFrame):
    df = balls.groupby("over")["total_runs"].mean().reset_index()

    plt.figure()
    plt.plot(df["over"], df["total_runs"])
    plt.title("Average Runs per Over (All Matches)")
    plt.xlabel("Over")
    plt.ylabel("Average Runs")
    save_plot("over_wise_avg_runs.png")


def team_wise_total_runs(balls: pd.DataFrame):
    df = balls.groupby("batting_team")["total_runs"].sum().sort_values(ascending=False)

    plt.figure()
    df.plot(kind="bar")
    plt.title("Total Runs by Team (All Overs)")
    plt.xlabel("Team")
    plt.ylabel("Total Runs")
    plt.xticks(rotation=45, ha="right")
    save_plot("team_wise_total_runs.png")


def player_wise_total_runs(balls: pd.DataFrame, top_n=15):
    df = balls.groupby("batsman")["total_runs"].sum().sort_values(ascending=False).head(top_n)

    plt.figure()
    df.plot(kind="bar")
    plt.title(f"Top {top_n} Batsmen by Total Runs")
    plt.xlabel("Batsman")
    plt.ylabel("Total Runs")
    plt.xticks(rotation=45, ha="right")
    save_plot("player_wise_top_runs.png")


# -----------------------------
# POWERPLAY (Overs 0-5)
# -----------------------------
def powerplay_team_avg_runs(balls: pd.DataFrame, top_n=10):
    pp = balls[balls["over"] < 6].copy()

    # avg powerplay runs per match for each team
    team_match_pp = pp.groupby(["id", "batting_team"])["total_runs"].sum().reset_index()
    avg_pp = team_match_pp.groupby("batting_team")["total_runs"].mean().sort_values(ascending=False).head(top_n)

    plt.figure()
    avg_pp.plot(kind="bar")
    plt.title(f"Top {top_n} Teams: Avg Powerplay Runs per Match")
    plt.xlabel("Team")
    plt.ylabel("Avg PP Runs")
    plt.xticks(rotation=45, ha="right")
    save_plot("powerplay_team_avg_runs.png")


def powerplay_team_wickets(balls: pd.DataFrame, top_n=10):
    pp = balls[balls["over"] < 6].copy()
    pp["wicket"] = pp["is_wicket"].fillna(0).astype(int)

    # avg wickets lost in powerplay per match for each team (lower is better)
    team_match_w = pp.groupby(["id", "batting_team"])["wicket"].sum().reset_index()
    avg_w = team_match_w.groupby("batting_team")["wicket"].mean().sort_values().head(top_n)

    plt.figure()
    avg_w.plot(kind="bar")
    plt.title(f"Top {top_n} Teams: Lowest Avg Powerplay Wickets Lost")
    plt.xlabel("Team")
    plt.ylabel("Avg PP Wickets Lost")
    plt.xticks(rotation=45, ha="right")
    save_plot("powerplay_team_low_wickets.png")


# -----------------------------
# DEATH OVERS (Overs 16-19)
# -----------------------------
def death_over_avg_runs(balls: pd.DataFrame):
    death = balls[(balls["over"] >= 16) & (balls["over"] <= 19)].copy()
    df = death.groupby("over")["total_runs"].mean().reset_index()

    plt.figure()
    plt.plot(df["over"], df["total_runs"])
    plt.title("Average Runs per Over (Death Overs 16–20)")
    plt.xlabel("Over")
    plt.ylabel("Average Runs")
    save_plot("death_over_avg_runs.png")


def death_over_top_finishers(balls: pd.DataFrame, top_n=15, min_balls=150):
    death = balls[(balls["over"] >= 16) & (balls["over"] <= 19)].copy()

    # runs + balls faced per batsman in death overs
    agg = death.groupby("batsman").agg(
        runs=("total_runs", "sum"),
        balls=("ball", "count"),
    )
    agg = agg[agg["balls"] >= min_balls].copy()
    agg["strike_rate"] = (agg["runs"] / agg["balls"]) * 100
    top = agg.sort_values("runs", ascending=False).head(top_n)

    plt.figure()
    top["runs"].plot(kind="bar")
    plt.title(f"Top {top_n} Finishers by Runs (Death Overs) [min balls={min_balls}]")
    plt.xlabel("Batsman")
    plt.ylabel("Death Overs Runs")
    plt.xticks(rotation=45, ha="right")
    save_plot("death_overs_top_finishers_runs.png")


def death_over_best_bowlers_economy(balls: pd.DataFrame, top_n=15, min_balls=150):
    death = balls[(balls["over"] >= 16) & (balls["over"] <= 19)].copy()

    # Economy = runs conceded per over
    agg = death.groupby("bowler").agg(
        runs_conceded=("total_runs", "sum"),
        balls=("ball", "count"),
    )
    agg = agg[agg["balls"] >= min_balls].copy()
    agg["overs"] = agg["balls"] / 6.0
    agg["economy"] = agg["runs_conceded"] / agg["overs"]
    best = agg.sort_values("economy", ascending=True).head(top_n)

    plt.figure()
    best["economy"].plot(kind="bar")
    plt.title(f"Top {top_n} Death Bowlers by Economy (Lower Better) [min balls={min_balls}]")
    plt.xlabel("Bowler")
    plt.ylabel("Death Overs Economy")
    plt.xticks(rotation=45, ha="right")
    save_plot("death_overs_best_bowlers_economy.png")


def main():
    balls = load_balls()

    # General
    over_wise_avg_runs(balls)
    team_wise_total_runs(balls)
    player_wise_total_runs(balls, top_n=15)

    # Powerplay
    powerplay_team_avg_runs(balls, top_n=10)
    powerplay_team_wickets(balls, top_n=10)

    # Death overs
    death_over_avg_runs(balls)
    death_over_top_finishers(balls, top_n=15, min_balls=150)
    death_over_best_bowlers_economy(balls, top_n=15, min_balls=150)

    print("\n✅ All plots generated in reports/plots/")


if __name__ == "__main__":
    main()