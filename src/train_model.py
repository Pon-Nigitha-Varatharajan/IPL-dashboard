import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    classification_report
)


# ---------------------------------------------------
# Load Feature Dataset
# ---------------------------------------------------
def load_features(path="data/processed/prematch_features.csv"):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.sort_values(["date", "id"]).reset_index(drop=True)

    # Ensure differential features exist
    if "win_pct_diff" not in df.columns:
        df["win_pct_diff"] = df["team1_win_pct_before"] - df["team2_win_pct_before"]

    if "form_diff" not in df.columns:
        df["form_diff"] = df["team1_form_last5"] - df["team2_form_last5"]

    return df


# ---------------------------------------------------
# Time-Aware Train-Test Split
# ---------------------------------------------------
def time_split(df, test_size=0.2):
    n = len(df)
    split_idx = int(n * (1 - test_size))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


# ---------------------------------------------------
# Build Models
# ---------------------------------------------------
def build_preprocess_and_models(cat_cols, num_cols):
    preprocess = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    logreg = LogisticRegression(max_iter=2000)

    rf = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        n_jobs=-1
    )

    xgb = XGBClassifier(
        n_estimators=700,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        eval_metric="logloss"
    )

    pipe_logreg = Pipeline([("preprocess", preprocess), ("model", logreg)])
    pipe_rf = Pipeline([("preprocess", preprocess), ("model", rf)])
    pipe_xgb = Pipeline([("preprocess", preprocess), ("model", xgb)])

    return pipe_logreg, pipe_rf, pipe_xgb


# ---------------------------------------------------
# Evaluation Function
# ---------------------------------------------------
def evaluate_model(model, X_test, y_test, name="Model"):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f"\n===== {name} =====")
    print("Accuracy:", round(acc, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))
    print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    return acc


# ---------------------------------------------------
# Feature Importance (Random Forest)
# ---------------------------------------------------
def plot_feature_importance(pipe_rf, save_path="reports/feature_importance.png"):
    os.makedirs("reports", exist_ok=True)

    preprocessor = pipe_rf.named_steps["preprocess"]
    model = pipe_rf.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    importances = model.feature_importances_

    feat_imp = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False)

    print("\nTop 15 Important Features:")
    print(feat_imp.head(15))

    plt.figure(figsize=(10, 6))
    plt.barh(feat_imp["feature"][:15], feat_imp["importance"][:15])
    plt.gca().invert_yaxis()
    plt.title("Top 15 Feature Importances (Random Forest)")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"\n📊 Feature importance plot saved to {save_path}")


# ---------------------------------------------------
# Main Training Pipeline
# ---------------------------------------------------
def main():
    df = load_features()

    y = df["team1_won"]
    X = df.drop(columns=["team1_won"])

    # Remove non-ML columns
    for col in ["id", "date", "season"]:
        if col in X.columns:
            X = X.drop(columns=[col])

    cat_cols = ["team1", "team2", "venue", "toss_winner", "toss_decision"]
    cat_cols = [c for c in cat_cols if c in X.columns]

    num_cols = [
        "toss_winner_is_team1",
        "venue_avg_first_innings_score",
        "team1_win_pct_before",
        "team2_win_pct_before",
        "team1_form_last5",
        "team2_form_last5",
        "h2h_team1_win_pct_before",
        "win_pct_diff",
        "form_diff",
    ]
    num_cols = [c for c in num_cols if c in X.columns]

    train_df, test_df = time_split(pd.concat([X, y], axis=1))
    y_train = train_df["team1_won"]
    X_train = train_df.drop(columns=["team1_won"])
    y_test = test_df["team1_won"]
    X_test = test_df.drop(columns=["team1_won"])

    pipe_logreg, pipe_rf, pipe_xgb = build_preprocess_and_models(cat_cols, num_cols)

    # Train Models
    pipe_logreg.fit(X_train, y_train)
    pipe_rf.fit(X_train, y_train)
    pipe_xgb.fit(X_train, y_train)

    # Evaluate
    evaluate_model(pipe_logreg, X_test, y_test, "Logistic Regression")
    evaluate_model(pipe_rf, X_test, y_test, "Random Forest")
    evaluate_model(pipe_xgb, X_test, y_test, "XGBoost")

    # Plot Feature Importance
    plot_feature_importance(pipe_rf)

    # Save models
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe_logreg, "models/model_logreg.pkl")
    joblib.dump(pipe_rf, "models/model_rf.pkl")
    joblib.dump(pipe_xgb, "models/model_xgb.pkl")

    print("\n✅ Models saved in models/ folder")


if __name__ == "__main__":
    main()