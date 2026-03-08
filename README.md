# IPL Analytics Suite

An end-to-end sports analytics and machine learning project built on 15+ seasons of IPL ball-by-ball data. The system combines pre-match prediction, live chase win probability modeling, interactive analytics, and explainable AI to generate data-driven cricket insights.

---

## Overview

This project analyzes historical IPL data to answer two major questions:

1. **Who is likely to win before the match starts?**
2. **How does the win probability change during a live chase?**

To solve this, the project includes:
- a **pre-match prediction engine**
- a **live match win probability model**
- **player-wise, team-wise, and phase-wise analytics**
- **SHAP-based interpretability**
- an interactive **Streamlit + Tableau dashboard**

---

## Key Features

- **Pre-Match Win Prediction**
  - Predicts likely winner before the match begins
  - Uses team form, head-to-head record, toss information, and venue factors

- **Live Chase Win Probability**
  - Predicts chasing team win probability during the 2nd innings
  - Updates based on score, wickets, balls remaining, current RR, and required RR

- **Interactive Analytics**
  - Player-wise analysis over years
  - Team-wise analysis over years
  - Over-wise scoring trends
  - Powerplay and death-over analysis

- **Dashboarding**
  - Streamlit app for interactive ML prediction and analytics
  - Tableau dashboard for visual cricket insights

---

## Tech Stack

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **XGBoost**
- **SHAP**
- **Matplotlib**
- **Streamlit**
- **Tableau**

---

## Project Structure

```bash
ipl-performance-analytics/
│
├── data/
│   ├── raw/
│   │   ├── IPL Matches 2008-2020.csv
│   │   ├── IPL Ball-by-Ball 2008-2020.csv
│   │
│   ├── processed/
│   │   ├── matches_cleaned.csv
│   │   ├── balls_cleaned.csv
│   │   ├── prematch_features.csv
│   │   ├── live_chase_features.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── live_feature_engineering.py
│   ├── train_live_model.py
│   ├── analysis_plots.py
│
├── app/
│   ├── streamlit_app.py
│
├── models/
│   ├── model_logreg.pkl
│   ├── model_rf.pkl
│   ├── model_xgb.pkl
│   ├── model_live_xgb.pkl
│
├── reports/
│   ├── feature_importance.png
│   ├── plots/
│
├── dashboard/
│   ├── IPL_Dashboard.twbx
│
├── requirements.txt
├── README.md
└── .gitignore