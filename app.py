import streamlit as st
import pandas as pd
import joblib
import os
from src.ingest import PROJECT_ROOT, load_data, validate_games, create_target, clean_data
from src.features import FEATURES, build_all_features, get_latest_team_stats

MODEL_PATH = os.path.join(PROJECT_ROOT, 'xgboost_engine.pkl')

st.set_page_config(page_title="Match outcome predictor", page_icon="⚽", layout="centered")
st.title("⚽ Match outcome predictor")
st.text("By VeNtADoOoR", text_alignment = 'center')
st.markdown("Filter by league, then select two teams to fetch their actual latest stats.")
st.divider()

LEAGUE_NAMES = {
    'GB1': 'Premier League (England)',
    'ES1': 'La Liga (Spain)',
    'IT1': 'Serie A (Italy)',
    'L1':  'Bundesliga (Germany)',
    'FR1': 'Ligue 1 (France)',
    'PO1': 'Primeira Liga (Portugal)',
    'NL1': 'Eredivisie (Netherlands)',
    'BE1': 'Jupiler Pro League (Belgium)',
    'TR1': 'Süper Lig (Turkey)',
    'GR1': 'Super League 1 (Greece)',
    'RU1': 'Premier Liga (Russia)',
    'UKR1' :'Premier Liga (Ukraine)',
    'DK1': 'Superligaen (Denmark)',
    'SC1': 'Scottish Premiership (Scotland)'
}

@st.cache_data
def load_and_prep_database():
    data = load_data()
    games = clean_data(create_target(validate_games(data['games'])))
    final_df = build_all_features(games, data['clubs'])
    return final_df, data['clubs']

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    st.error("No trained model found. Run `python src/train.py` first.")
    st.stop()

with st.spinner("Connecting to data ..."):
    df, clubs_df = load_and_prep_database()
    model = load_model()
    
    valid_club_ids = set(df['home_club_id']).union(set(df['away_club_id']))
    active_clubs = clubs_df[clubs_df['club_id'].isin(valid_club_ids)].copy()

if 'domestic_competition_id' in active_clubs.columns:
    available_leagues = active_clubs['domestic_competition_id'].dropna().unique()
    available_leagues = sorted(list(available_leagues))
    st.subheader("🌍 Select Competition")
    selected_league_id = st.selectbox(
        "League", 
        options=available_leagues,
        format_func=lambda x: LEAGUE_NAMES.get(x, x),
        label_visibility="collapsed"
    )
    filtered_clubs = active_clubs[active_clubs['domestic_competition_id'] == selected_league_id]
else:
    filtered_clubs = active_clubs

club_dict = dict(zip(filtered_clubs['name'], filtered_clubs['club_id']))
team_names = sorted(list(club_dict.keys()))

st.markdown("<br>", unsafe_allow_html=True)
col1, col2 = st.columns(2)

with col1:
    st.subheader("🏠 Home Team")
    home_team = st.selectbox("Select Home Team:", team_names, index=0)
    
with col2:
    st.subheader("✈️ Away Team")
    safe_index = 1 if len(team_names) > 1 else 0
    away_team = st.selectbox("Select Away Team:", team_names, index=safe_index)

last_data_date = df['date'].max()
match_date = st.date_input(
    "Match date:",
    value=last_data_date + pd.Timedelta(days=7),
    min_value=last_data_date + pd.Timedelta(days=1),
    help=f"Match data ends on {last_data_date.date()}."
)

if home_team == away_team:
    st.warning("⚠️ Please select two different teams.")
else:
    home_id = club_dict[home_team]
    away_id = club_dict[away_team]

    home_stats = get_latest_team_stats(df, home_id, match_date)
    away_stats = get_latest_team_stats(df, away_id, match_date)
    
    form_diff = home_stats['form'] - away_stats['form']
    gd_adv = home_stats['gd'] - away_stats['gd']
    rest_adv = home_stats['rest_days'] - away_stats['rest_days']

    elo_diff = home_stats['elo'] - away_stats['elo']

    input_dict = {
        'form_difference': [form_diff],
        'goal_difference_advantage': [gd_adv],
        'rest_days_advantage': [rest_adv],
        'elo_difference': [elo_diff]
    }

    input_data = pd.DataFrame(input_dict)[FEATURES]

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔮 Predict Match", type="primary", use_container_width=True):
        
        probs = model.predict_proba(input_data)[0]
        
        with st.expander("🔍 Features"):
            st.write(f"**{home_team}** (Last Known Form): {home_stats['form']} pts | Goal Diff: {home_stats['gd']} | Rested: {home_stats['rest_days']} days | Elo: {home_stats['elo']:.0f} | Last match: {home_stats['last_match'].date()}")
            st.write(f"**{away_team}** (Last Known Form): {away_stats['form']} pts | Goal Diff: {away_stats['gd']} | Rested: {away_stats['rest_days']} days | Elo: {away_stats['elo']:.0f} | Last match: {away_stats['last_match'].date()}")
            st.write(f"**Net Advantage for {home_team}:** Form ({form_diff}), GD ({gd_adv}), Rest ({rest_adv}), Elo ({elo_diff:.0f})")

        st.divider()
        st.subheader(f"📊 The model's prediction: {home_team} vs {away_team}")
        
        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.metric(f"🏠 {home_team} Win", f"{probs[1] * 100:.1f}%")
        res_col2.metric("🤝 Draw", f"{probs[0] * 100:.1f}%")
        res_col3.metric(f"✈️ {away_team} Win", f"{probs[2] * 100:.1f}%")
        
        st.progress(float(probs[1]), text="Home Win Probability")
        st.progress(float(probs[0]), text="Draw Probability")
        st.progress(float(probs[2]), text="Away Win Probability")