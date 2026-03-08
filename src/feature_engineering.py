import pandas as pd
import numpy as np
import os


def compute_first_innings_scores(balls: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """
    Returns dataframe: match_id, first_innings_score
    """
    # First innings total for each match
    inn1 = balls[balls["inning"] == 1].groupby("id")["total_runs"].sum().reset_index()
    inn1.columns = ["id", "first_innings_score"]

    # Attach venue
    out = matches[["id", "venue"]].merge(inn1, on="id", how="left")
    return out


def compute_venue_avg_first_innings(matches: pd.DataFrame, balls: pd.DataFrame) -> pd.DataFrame:
    """
    Returns dataframe: venue, venue_avg_first_innings_score
    """
    inn1 = compute_first_innings_scores(balls, matches)
    venue_avg = inn1.groupby("venue")["first_innings_score"].mean().reset_index()
    venue_avg.columns = ["venue", "venue_avg_first_innings_score"]
    return venue_avg


def build_prematch_features(matches: pd.DataFrame, balls: pd.DataFrame) -> pd.DataFrame:
    # Sort by date so "before match" features are correct
    matches = matches.copy()
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    matches = matches.sort_values(["date", "id"]).reset_index(drop=True)

    # Venue average first innings score
    venue_avg = compute_venue_avg_first_innings(matches, balls)
    matches = matches.merge(venue_avg, on="venue", how="left")

    # Basic engineered columns
    matches["toss_winner_is_team1"] = (matches["toss_winner"] == matches["team1"]).astype(int)
    matches["team1_won"] = (matches["winner"] == matches["team1"]).astype(int)

    # Track rolling stats BEFORE each match
    team_played = {}
    team_wins = {}

    # For last-5 form
    team_last_results = {}  # team -> list of 0/1 (win)

    # For head-to-head BEFORE each match
    h2h_played = {}  # key=(A,B sorted) -> count
    h2h_wins_team1 = {}  # key=(team1,team2 exact order) is tricky; we will store wins for both directions

    rows = []

    for _, r in matches.iterrows():
        t1 = r["team1"]
        t2 = r["team2"]

        # Initialize team stats
        for t in [t1, t2]:
            team_played.setdefault(t, 0)
            team_wins.setdefault(t, 0)
            team_last_results.setdefault(t, [])

        # Win% BEFORE match
        t1_played = team_played[t1]
        t2_played = team_played[t2]
        t1_win_pct = (team_wins[t1] / t1_played) if t1_played > 0 else 0.5
        t2_win_pct = (team_wins[t2] / t2_played) if t2_played > 0 else 0.5

        # Form last 5 BEFORE match
        t1_last5 = team_last_results[t1][-5:]
        t2_last5 = team_last_results[t2][-5:]
        t1_form = (sum(t1_last5) / len(t1_last5)) if len(t1_last5) > 0 else 0.5
        t2_form = (sum(t2_last5) / len(t2_last5)) if len(t2_last5) > 0 else 0.5

        # Head-to-head BEFORE match (team1 vs team2)
        key_sorted = tuple(sorted([t1, t2]))
        played_h2h = h2h_played.get(key_sorted, 0)

        # We store wins for exact ordered pair
        key_exact = (t1, t2)
        team1_h2h_wins = h2h_wins_team1.get(key_exact, 0)

        h2h_team1_win_pct = (team1_h2h_wins / played_h2h) if played_h2h > 0 else 0.5

        # Save row features
        rows.append({
            "id": r["id"],
            "date": r["date"],
            "season": r.get("season", np.nan),  # season not in your file; safe
            "city": r.get("city", np.nan),
            "venue": r["venue"],
            "team1": t1,
            "team2": t2,
            "toss_winner": r["toss_winner"],
            "toss_decision": r["toss_decision"],
            "toss_winner_is_team1": r["toss_winner_is_team1"],
            "venue_avg_first_innings_score": r["venue_avg_first_innings_score"],
            "team1_win_pct_before": t1_win_pct,
            "team2_win_pct_before": t2_win_pct,
            "team1_form_last5": t1_form,
            "team2_form_last5": t2_form,
            "h2h_team1_win_pct_before": h2h_team1_win_pct,
            "team1_won": r["team1_won"]
        })

        # -------------------------
        # Update stats AFTER match
        # -------------------------
        winner = r["winner"]

        # update played
        team_played[t1] += 1
        team_played[t2] += 1

        # update wins
        if winner == t1:
            team_wins[t1] += 1
            team_last_results[t1].append(1)
            team_last_results[t2].append(0)

            # head-to-head updates
            h2h_wins_team1[(t1, t2)] = h2h_wins_team1.get((t1, t2), 0) + 1
        elif winner == t2:
            team_wins[t2] += 1
            team_last_results[t1].append(0)
            team_last_results[t2].append(1)

            # if team2 won, then in reverse direction team1 did NOT win
            h2h_wins_team1[(t2, t1)] = h2h_wins_team1.get((t2, t1), 0) + 1
        else:
            # ties / weird cases: treat as half-win in form, but keep simple
            team_last_results[t1].append(0)
            team_last_results[t2].append(0)

        # update h2h played
        h2h_played[key_sorted] = h2h_played.get(key_sorted, 0) + 1

    return pd.DataFrame(rows)


def main():
    matches_path = "data/processed/matches_cleaned.csv"
    balls_path = "data/processed/balls_cleaned.csv"
    out_path = "data/processed/prematch_features.csv"

    matches = pd.read_csv(matches_path)
    balls = pd.read_csv(balls_path)

    df = build_prematch_features(matches, balls)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)

    print("✅ Saved:", out_path)
    print("Final prematch feature dataset shape:", df.shape)
    print(df.head(3))


if __name__ == "__main__":
    main()