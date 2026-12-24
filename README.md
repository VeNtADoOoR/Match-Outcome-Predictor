# ⚽ Match Outcome Predictor

Predicts the result of a football match (home win, draw or away win) from each team's strength and recent form, using XGBoost and a Streamlit web app.

Pick a league, two teams and a match date, and the app returns a probability for each outcome.

## Results

The model is trained on the older 80% of matches and tested on the newest 20%: 7,481 matches from August 2025 to June 2026.

| Model | Accuracy | Log loss |
|---|---|---|
| Always predict a home win | 43.7% | – |
| XGBoost without Elo (3 features) | 47.5% | 1.042 |
| **XGBoost with Elo (4 features)** | **50.0%** | **1.011** |

The model beats the naive baseline by about 6 points. It finds 78% of home wins and 51% of away wins, but almost never ranks a draw as the most likely result.

## How it works

```
games.csv, clubs.csv  →  ingest.py  →  features.py  →  train.py  →  app.py
```

1. **Clean** (`src/ingest.py`): keeps domestic league matches from 2019 onward. That leaves 37,027 of 88,807 matches, up to June 2026.
2. **Build features** (`src/features.py`): compares the two teams on the four features below.
3. **Train and evaluate** (`src/train.py`): prints the results above, then trains the app's model on all matches and saves it.
4. **Predict** (`app.py`): loads the saved model and shows the probabilities.

| Feature (home minus away) | What it measures |
|---|---|
| `elo_difference` | Team strength: an Elo rating updated after every league match |
| `form_difference` | Points from the last 5 league matches of the season |
| `goal_difference_advantage` | Goal difference over the same matches |
| `rest_days_advantage` | Days since the previous league match, capped at 14 |

Every feature uses only matches played before the one being predicted, so a match's own result never leaks into its features.

## Run it locally

Tested with Python 3.14.

```bash
git clone https://github.com/VeNtADoOoR/Match-Outcome-Predictor.git
cd Match-Outcome-Predictor
pip install -r requirements.txt
streamlit run app.py
```

The data and a trained model are included, so the app works right away. To reproduce the results and retrain the app's model:

```bash
python src/train.py
```

This overwrites `xgboost_engine.pkl`. Restart the app to use the new model.

## Project structure

```
├── app.py                 # Streamlit app
├── src/
│   ├── ingest.py          # Loading, cleaning, target creation
│   ├── features.py        # Elo, form, goal difference and rest days
│   └── train.py           # Training, evaluation and saving the model
├── Data/                  # games.csv, clubs.csv
├── Notebooks/testing.ipynb
├── xgboost_engine.pkl     # Trained model
└── requirements.txt
```
