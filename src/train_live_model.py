import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix

from xgboost import XGBClassifier


def load_live_data(path="data/processed/live_chase_features.csv"):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values(["date", "id"]).reset_index(drop=True)
    return df


def time_split_by_match(df, test_size=0.2):
    """
    Split by match IDs (not by balls) to avoid leakage.
    df MUST contain columns: id, date
    """
    match_dates = df.groupby("id")["date"].min().reset_index().sort_values("date")
    match_ids = match_dates["id"].tolist()

    split_idx = int(len(match_ids) * (1 - test_size))
    train_ids = set(match_ids[:split_idx])
    test_ids = set(match_ids[split_idx:])

    train_df = df[df["id"].isin(train_ids)].copy()
    test_df = df[df["id"].isin(test_ids)].copy()
    return train_df, test_df


def main():
    df = load_live_data()

    # ✅ Split FIRST (while id/date still exist)
    train_df, test_df = time_split_by_match(df, test_size=0.2)

    # Target
    y_train = train_df["chasing_team_wins"]
    y_test = test_df["chasing_team_wins"]

    # Features (drop target + identifiers after split)
    X_train = train_df.drop(columns=["chasing_team_wins", "id", "date"])
    X_test = test_df.drop(columns=["chasing_team_wins", "id", "date"])

    cat_cols = ["venue", "batting_team", "bowling_team"]
    cat_cols = [c for c in cat_cols if c in X_train.columns]

    num_cols = [
        "target", "current_score", "runs_needed",
        "balls_remaining", "wickets_in_hand",
        "current_rr", "required_rr"
    ]
    num_cols = [c for c in num_cols if c in X_train.columns]

    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    xgb = XGBClassifier(
        n_estimators=900,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        eval_metric="logloss"
    )

    model = Pipeline(steps=[("preprocess", preprocess), ("model", xgb)])

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print("\n===== LIVE CHASE MODEL (XGBoost) =====")
    print("Accuracy:", round(acc, 4))
    print("ROC-AUC:", round(auc, 4))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model_live_xgb.pkl")
    print("\n✅ Saved: models/model_live_xgb.pkl")


if __name__ == "__main__":
    main()