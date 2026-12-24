import os
import joblib
#from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, log_loss
from xgboost import XGBClassifier
from ingest import PROJECT_ROOT, load_data, validate_games, create_target, clean_data
from features import FEATURES, build_all_features

MODEL_PATH = os.path.join(PROJECT_ROOT, 'xgboost_engine.pkl')

def split_by_date(df, test_size=0.2):
    """
    Trains on the older matches and tests on the most recent ones, like in real use.
    Matches played on the same day always stay on the same side.
    """
    cutoff = df['date'].quantile(1 - test_size)
    return df[df['date'] < cutoff], df[df['date'] >= cutoff]

def train_baseline_model(X_train, y_train):
    """
    (Initializes and trains the Random Forest classifier.) --> old model
    Now I'll try with the extreme gradient boosting model (aka XGBoost)
    """
    # n_estimators = 100 decision trees voting on the outcome
    # max_depth = 5 prevents the model from over-complicating and memorizing the data

    #Old model --> 48.76% accuracy
    #model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)

    #New one --> 48.56% accuracy (both measured with the old random split)
    model = XGBClassifier(
        n_estimators=100, 
        learning_rate=0.1, 
        max_depth=4, 
        random_state=42,
        eval_metric='mlogloss'
    )
    model.fit(X_train, y_train)
    
    return model

def evaluate_model(model, X_test, y_test, title):
    """
    Tests the model on unseen data and prints the final report.
    """
    probabilities = model.predict_proba(X_test)
    predictions = probabilities.argmax(axis=1)
    
    accuracy = accuracy_score(y_test, predictions)
    print("\n" + "="*40)
    print(f"*|* {title} *|*")
    print("="*40)
    print(f"Overall Accuracy: {accuracy * 100:.2f}%")
    print(f"Log loss: {log_loss(y_test, probabilities):.4f}\n")
    
    print("Detailed Classification Report:")
    # 0 = Draw, 1 = Home Win, 2 = Away Win
    print(classification_report(y_test, predictions, target_names=['Draw (0)', 'Home Win (1)', 'Away Win (2)'], zero_division=0))

if __name__ == "__main__":
    #Run the entire ETL pipeline automatically
    print("Loading and cleaning data...")
    data = load_data()
    games = validate_games(data['games'])
    games = create_target(games)
    clean_games = clean_data(games)
    
    print("Calculating dynamic features...")
    final_data = build_all_features(clean_games, data['clubs'])
    
    train_df, test_df = split_by_date(final_data)
    print(f"\nTraining on {len(train_df)} matches, testing on {len(test_df)} "
          f"from {test_df['date'].min().date()} to {test_df['date'].max().date()}")
    print(f"Always predicting a home win: {(test_df['outcome'] == 1).mean() * 100:.2f}% accuracy")

    # Compare with and without Elo to see what it brings
    feature_sets = {
        'WITHOUT ELO': [f for f in FEATURES if f != 'elo_difference'],
        'WITH ELO': FEATURES,
    }
    for title, features in feature_sets.items():
        model = train_baseline_model(train_df[features], train_df['outcome'])
        evaluate_model(model, test_df[features], test_df['outcome'], title)

    # The app gets a model trained on every match, including the most recent ones
    final_model = train_baseline_model(final_data[FEATURES], final_data['outcome'])
    joblib.dump(final_model, MODEL_PATH)
    print(f"Saved the app's model to {MODEL_PATH}")
