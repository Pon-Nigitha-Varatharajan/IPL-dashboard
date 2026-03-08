import pandas as pd
import os


def load_data(matches_path, balls_path):
    matches = pd.read_csv(matches_path)
    balls = pd.read_csv(balls_path)
    return matches, balls


def remove_problematic_teams(matches):
    bad_teams = {
        "Pune Warriors",
        "Rising Pune Supergiant",
        "Rising Pune Supergiants",
        "Deccan Chargers",
        "Gujarat Lions",
        "Kochi Tuskers Kerala"
    }

    mask_bad = (
        matches["team1"].isin(bad_teams) |
        matches["team2"].isin(bad_teams) |
        matches["toss_winner"].isin(bad_teams) |
        matches["winner"].isin(bad_teams)
    )

    return matches.loc[~mask_bad].copy()


def remove_no_result(matches):
    # Drop matches where winner is missing
    matches = matches[matches["winner"].notna()].copy()
    return matches


def sync_ball_data(matches, balls):
    valid_ids = set(matches["id"].unique())
    balls = balls[balls["id"].isin(valid_ids)].copy()
    return balls


def save_processed_data(matches, balls, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    matches.to_csv(os.path.join(output_dir, "matches_cleaned.csv"), index=False)
    balls.to_csv(os.path.join(output_dir, "balls_cleaned.csv"), index=False)

    print("✅ Cleaned data saved successfully!")


def main():
    # Define paths
    matches_path = "data/raw/IPL Matches 2008-2020.csv"
    balls_path = "data/raw/IPL Ball-by-Ball 2008-2020.csv"
    output_dir = "data/processed"

    print("Loading data...")
    matches, balls = load_data(matches_path, balls_path)

    print("Removing discontinued teams...")
    matches = remove_problematic_teams(matches)

    print("Dropping no-result matches...")
    matches = remove_no_result(matches)

    print("Syncing ball-by-ball data...")
    balls = sync_ball_data(matches, balls)

    print("Parsing date column...")
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")

    print("Saving cleaned data...")
    save_processed_data(matches, balls, output_dir)

    print("Final Matches Shape:", matches.shape)
    print("Final Balls Shape:", balls.shape)


if __name__ == "__main__":
    main()