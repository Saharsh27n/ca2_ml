# 🧭 Wanderlust — AI Travel Recommendation System

A machine learning-powered travel recommendation system that suggests the best **Indian travel destinations** based on user preferences. Built with **KNN, Cosine Similarity, Random Forest, SVM**, and a **Hybrid Ensemble** model, served via a **Flask** web application.

---

## 📸 Screenshots

### Home Page

The landing page features a modern dark UI with a preference form where users enter their travel criteria.

### Results Page

Recommended destinations are displayed as cards with budget, duration, rating, weather tags, and similarity match scores.

---

## 🚀 Features

- 🤖 **AI-Powered Recommendations** — Uses 4 ML models combined via majority voting
- 🗺️ **300 Indian Destinations** — Covers mountains, beaches, heritage sites, wildlife, adventure, and more
- 🎨 **Modern, Premium UI** — Dark theme with glassmorphism, gradient accents, and travel-themed animations
- ⚡ **Instant Results** — Pre-trained models load at startup for fast predictions
- 📱 **Responsive Design** — Works on desktop, tablet, and mobile devices
- 🔤 **Text Preprocessing** — Cleans and normalizes user input for accurate matching
- 🔄 **Dual Mode** — Switch between KNN-only and Hybrid model with a single variable

---

## 📁 Project Structure

```
CA2 ML/
│
├── travel_dataset.csv                          # Dataset — 300 Indian travel destinations
├── travel_recommendation.ipynb                 # Notebook — KNN model training & EDA
├── travel_recommendation_hybrid_models.ipynb   # Notebook — Hybrid models (KNN + Cosine + RF + SVM)
│
├── app.py                                      # Flask web application (supports KNN & Hybrid mode)
├── templates/
│   ├── index.html                              # Home page (preference form)
│   └── results.html                            # Results page (recommendation cards)
├── static/
│   └── style.css                               # Styling (dark theme, animations)
│
├── # --- Original KNN Model Files ---
├── knn_model.pkl                               # Trained KNN model
├── scaler.pkl                                  # StandardScaler
├── weather_encoder.pkl                         # LabelEncoder for Weather
├── trip_type_encoder.pkl                       # LabelEncoder for Trip_Type
├── travel_data_clean.pkl                       # Cleaned dataset
│
├── # --- Hybrid Model Files ---
├── hybrid_knn_model.pkl                        # KNN model (retrained for hybrid)
├── hybrid_random_forest.pkl                    # Random Forest classifier
├── hybrid_svm.pkl                              # SVM classifier
├── hybrid_scaler.pkl                           # StandardScaler (hybrid)
├── hybrid_weather_encoder.pkl                  # Weather encoder (hybrid)
├── hybrid_trip_type_encoder.pkl                # Trip_Type encoder (hybrid)
├── hybrid_place_encoder.pkl                    # Place label encoder (for RF & SVM)
├── hybrid_feature_matrix.pkl                   # Scaled features + place names (for Cosine)
├── hybrid_travel_data_clean.pkl                # Cleaned dataset (hybrid)
│
└── README.md                                   # This file
```

---

## 📊 Dataset

The dataset (`travel_dataset.csv`) contains **300 unique Indian tourist destinations** with the following columns:

| Column          | Description                           | Example Values                                                            |
| --------------- | ------------------------------------- | ------------------------------------------------------------------------- |
| `Place`         | Destination name                      | Manali, Goa, Jaipur                                                       |
| `Budget`        | Estimated trip cost in ₹ (per person) | 3,000 — 30,000                                                            |
| `Weather`       | Climate type                          | cold, hot, humid, moderate                                                |
| `Trip_Type`     | Category of trip                      | mountains, beach, heritage, adventure, nature, city, wildlife, pilgrimage |
| `Duration_Days` | Recommended trip length               | 2 — 10 days                                                               |
| `Rating`        | Destination rating                    | 3.7 — 4.9                                                                 |

### Distribution

| Trip Type  | Count |     | Weather  | Count |
| ---------- | ----- | --- | -------- | ----- |
| Nature     | 64    |     | Cold     | 99    |
| Heritage   | 48    |     | Moderate | 73    |
| Mountains  | 37    |     | Hot      | 67    |
| Adventure  | 35    |     | Humid    | 61    |
| Wildlife   | 32    |     |          |       |
| Pilgrimage | 30    |     |          |       |
| Beach      | 30    |     |          |       |
| City       | 24    |     |          |       |

---

## 🛠️ Tech Stack

| Component               | Technology                                              |
| ----------------------- | ------------------------------------------------------- |
| **Machine Learning**    | scikit-learn (KNN, Cosine Similarity, Random Forest, SVM) |
| **Data Processing**     | pandas, numpy                                           |
| **Model Serialization** | pickle                                                  |
| **Backend**             | Flask (Python)                                          |
| **Frontend**            | HTML5, CSS3, JavaScript                                 |
| **Fonts**               | Google Fonts — Pacifico, Outfit, Poppins                |
| **Notebook**            | Jupyter Notebook                                        |

---

## ⚙️ How It Works

### KNN-Only Mode

```
User Input → Text Preprocessing → Label Encoding → Feature Scaling → KNN Model → Top 5 Recommendations
```

### Hybrid Mode

```
User Input → Text Preprocessing → Label Encoding → Feature Scaling
    ├── KNN Model          → Top 5
    ├── Cosine Similarity  → Top 5
    ├── Random Forest      → Top 5
    └── SVM                → Top 5
                    ↓
        Majority Voting (Counter)
                    ↓
          Top 5 Hybrid Recommendations
```

### Pipeline Steps

1. **User enters preferences** — budget, weather, trip type, duration, minimum rating
2. **Text preprocessing** — input is cleaned (lowercase, stripped, special chars removed)
3. **Encoding** — categorical values (weather, trip type) are converted to numbers using `LabelEncoder`
4. **Scaling** — all features are normalized using `StandardScaler` so no single feature dominates
5. **Model prediction**:
   - **KNN** — finds 5 nearest neighbors using Euclidean distance
   - **Cosine Similarity** — finds 5 most similar destinations by vector angle
   - **Random Forest** — predicts top 5 destinations using ensemble of decision trees
   - **SVM** — predicts top 5 destinations using support vector classification
6. **Majority Voting** — destinations appearing in multiple model outputs are ranked higher
7. **Results displayed** — matching destinations are shown as ranked cards with confidence scores

---

## 🏃 How to Run

### Prerequisites

- Python 3.8+
- pip

### 1. Install Dependencies

```bash
pip install flask pandas numpy scikit-learn
```

### 2. Train the Models (if `.pkl` files are missing)

**For KNN-only model:**
Open `travel_recommendation.ipynb` in Jupyter Notebook and run all cells.

**For Hybrid model:**
Open `travel_recommendation_hybrid_models.ipynb` in Jupyter Notebook and run all cells.

### 3. Run the Flask App

```bash
python app.py
```

### 4. Open in Browser

Visit: **http://127.0.0.1:5000/**

---

## 🔄 Switching Between KNN and Hybrid Mode

The Flask app supports two recommendation modes, controlled by a single variable in `app.py`:

```python
# Line 17 in app.py
MODEL_MODE = "hybrid"  # Change to "knn" for original KNN-only mode
```

| Mode | `MODEL_MODE` | Models Used | `.pkl` Files |
|------|-------------|-------------|--------------|
| KNN Only | `"knn"` | KNN | `knn_model.pkl`, `scaler.pkl`, `weather_encoder.pkl`, `trip_type_encoder.pkl`, `travel_data_clean.pkl` |
| Hybrid | `"hybrid"` | KNN + Cosine + RF + SVM | All `hybrid_*.pkl` files |

> **Note**: The original KNN model files remain unchanged. The hybrid mode uses entirely separate `.pkl` files with the `hybrid_` prefix.

---

## 🧪 Sample Prediction

**Input:**
| Budget | Weather | Trip Type | Duration | Min Rating |
|--------|---------|-----------|----------|------------|
| ₹12,000 | Cold | Mountains | 4 days | 4.0 |

**KNN Output:**

1. 🥇 **Pithoragarh** — ₹7,000 | Cold | Mountains | 4 days | ⭐ 4.0
2. 🥈 **Auli** — ₹10,000 | Cold | Mountains | 4 days | ⭐ 4.3
3. 🥉 **Pelling** — ₹8,000 | Cold | Mountains | 4 days | ⭐ 4.2
4. **Langza** — ₹7,500 | Cold | Nature | 4 days | ⭐ 4.1
5. **Dhankar** — ₹6,500 | Cold | Mountains | 4 days | ⭐ 4.0

**Hybrid Output** combines results from all 4 models — destinations recommended by multiple models rank highest with a vote-based confidence score (e.g., 4/4 = recommended by all models).

---

## 📈 Model Comparison

| Model | Approach | Strengths | Weaknesses |
|-------|----------|-----------|------------|
| **KNN** | Euclidean distance to find nearest neighbors | Simple, intuitive, no training phase | Sensitive to scaling, slow with large data |
| **Cosine Similarity** | Angle between feature vectors | Scale-invariant, direction-based | Ignores magnitude, no learning |
| **Random Forest** | Ensemble of decision trees | Handles non-linear patterns, robust | Needs data per class, can overfit |
| **SVM** | Optimal hyperplane separation | Effective in high dimensions | Slow to train, approximate probabilities |
| **Hybrid** | Majority voting across all models | Reduces bias, more robust | Slightly more complex |

### Why Hybrid?

- **Diversity** — Each model uses a different mathematical approach, so a consensus recommendation is more reliable
- **Error Cancellation** — Individual model blind spots are compensated by others
- **Confidence** — Vote count serves as a built-in confidence indicator (4/4 = strong match)
- **Robustness** — Less sensitive to any single model's hyperparameter choices

---

## 👤 Saharsh Singh

**CA2 Machine Learning Project**

---
