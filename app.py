"""
Travel Recommendation System - Flask Web App
Supports two modes:
  - "knn"    -> Original KNN-only recommendations
  - "hybrid" -> Hybrid model (KNN + Cosine + Random Forest + SVM with majority voting)

Change MODEL_MODE below to switch between them.
"""

from flask import Flask, render_template, request
import pickle
import numpy as np
import re

# --- MODEL MODE CONFIGURATION ---
# Set to "knn" for KNN-only mode, or "hybrid" for Hybrid mode
MODEL_MODE = "hybrid"  # Change this to "knn" to use original KNN-only model

# --- Initialize Flask App ---
app = Flask(__name__)

# --- Load Model Files Based on MODE ---
if MODEL_MODE == "knn":
    # --- KNN-Only Mode ---
    model = pickle.load(open('knn_model.pkl', 'rb'))
    weather_enc = pickle.load(open('weather_encoder.pkl', 'rb'))
    trip_enc = pickle.load(open('trip_type_encoder.pkl', 'rb'))
    scaler = pickle.load(open('scaler.pkl', 'rb'))
    df = pickle.load(open('travel_data_clean.pkl', 'rb'))

    print("[OK] KNN-only mode loaded!")
    print(f"   Dataset: {df.shape[0]} destinations ready")

elif MODEL_MODE == "hybrid":
    # --- Hybrid Mode ---
    # Load lightweight files at startup
    weather_enc = pickle.load(open('hybrid_weather_encoder.pkl', 'rb'))
    trip_enc = pickle.load(open('hybrid_trip_type_encoder.pkl', 'rb'))
    scaler = pickle.load(open('hybrid_scaler.pkl', 'rb'))
    knn_model = pickle.load(open('hybrid_knn_model.pkl', 'rb'))
    place_enc = pickle.load(open('hybrid_place_encoder.pkl', 'rb'))
    feature_data = pickle.load(open('hybrid_feature_matrix.pkl', 'rb'))
    X_scaled = feature_data['X_scaled']
    places = feature_data['places']
    df = pickle.load(open('hybrid_travel_data_clean.pkl', 'rb'))

    # Heavy models (RF, SVM) loaded lazily on first request
    rf_model = None
    svm_model = None

    print("[OK] Hybrid mode loaded! (KNN + Cosine + Random Forest + SVM)")
    print(f"   Dataset: {df.shape[0]} destinations ready")

else:
    raise ValueError(f"Invalid MODEL_MODE: '{MODEL_MODE}'. Use 'knn' or 'hybrid'.")


# --- Text preprocessing (same as notebook) ---
def clean_text(text):
    text = str(text).strip().lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def load_heavy_models():
    """Load RF and SVM models lazily on first request."""
    global rf_model, svm_model
    if rf_model is None:
        rf_model = pickle.load(open('hybrid_random_forest.pkl', 'rb'))
    if svm_model is None:
        svm_model = pickle.load(open('hybrid_svm.pkl', 'rb'))


# --- Home Page ---
@app.route('/')
def home():
    return render_template('index.html')


# --- Recommendation Route ---
@app.route('/recommend', methods=['POST'])
def recommend():
    try:
        # Get user inputs from the form
        budget = float(request.form['budget'])
        weather = clean_text(request.form['weather'])
        trip_type = clean_text(request.form['trip_type'])
        duration = int(request.form['duration'])
        rating = float(request.form['rating'])

        # Encode categorical inputs
        weather_encoded = weather_enc.transform([weather])[0]
        trip_type_encoded = trip_enc.transform([trip_type])[0]

        # Create input array and scale it
        user_input = np.array([[budget, weather_encoded, trip_type_encoded, duration, rating]])
        user_input_scaled = scaler.transform(user_input)

        if MODEL_MODE == "knn":
            # --- KNN-Only Prediction ---
            distances, indices = model.kneighbors(user_input_scaled)

            recommendations = []
            for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), 1):
                row = df.iloc[idx]
                recommendations.append({
                    'rank': rank,
                    'place': row['Place'].title(),
                    'budget': int(row['Budget']),
                    'weather': row['Weather'].title(),
                    'trip_type': row['Trip_Type'].title(),
                    'duration': int(row['Duration_Days']),
                    'rating': row['Rating'],
                    'score': round(1 / (1 + dist), 4)
                })

        elif MODEL_MODE == "hybrid":
            # --- Hybrid Prediction (Majority Voting) ---
            from sklearn.metrics.pairwise import cosine_similarity
            from collections import Counter

            # Load heavy models on first request
            load_heavy_models()

            # 1. KNN
            _, knn_idx = knn_model.kneighbors(user_input_scaled)
            knn_recs = [places[i].title() for i in knn_idx[0]]

            # 2. Cosine Similarity
            cos_scores = cosine_similarity(user_input_scaled, X_scaled)[0]
            cos_idx = cos_scores.argsort()[::-1][:5]
            cos_recs = [places[i].title() for i in cos_idx]

            # 3. Random Forest
            rf_proba = rf_model.predict_proba(user_input_scaled)[0]
            rf_top = rf_proba.argsort()[::-1][:5]
            rf_recs = [place_enc.inverse_transform([rf_model.classes_[i]])[0].title() for i in rf_top]

            # 4. SVM
            svm_proba = svm_model.predict_proba(user_input_scaled)[0]
            svm_top = svm_proba.argsort()[::-1][:5]
            svm_recs = [place_enc.inverse_transform([svm_model.classes_[i]])[0].title() for i in svm_top]

            # Majority Voting
            all_recs = knn_recs + cos_recs + rf_recs + svm_recs
            votes = Counter(all_recs)
            top_places = votes.most_common(5)

            recommendations = []
            for rank, (place, vote_count) in enumerate(top_places, 1):
                place_lower = place.lower()
                row = df[df['Place'] == place_lower].iloc[0]
                recommendations.append({
                    'rank': rank,
                    'place': place,
                    'budget': int(row['Budget']),
                    'weather': row['Weather'].title(),
                    'trip_type': row['Trip_Type'].title(),
                    'duration': int(row['Duration_Days']),
                    'rating': row['Rating'],
                    'score': round(vote_count / 4, 4)
                })

        # User preferences to display on results
        user_prefs = {
            'budget': int(budget),
            'weather': weather.title(),
            'trip_type': trip_type.title(),
            'duration': duration,
            'rating': rating
        }

        return render_template('results.html',
                               recommendations=recommendations,
                               user_prefs=user_prefs)

    except Exception as e:
        return render_template('index.html', error=str(e))


# --- Run the App ---
if __name__ == '__main__':
    app.run(debug=True, port=5000)
