# 🧭 Wanderlust — AI Travel Recommendation System

A machine learning-powered travel recommendation system that suggests the best **Indian travel destinations** based on user preferences. Built with **KNN (K-Nearest Neighbors)** and served via a **Flask** web application.

---

## 📸 Screenshots

### Home Page

The landing page features a modern dark UI with a preference form where users enter their travel criteria.

### Results Page

Recommended destinations are displayed as cards with budget, duration, rating, weather tags, and similarity match scores.

---

## 🚀 Features

- 🤖 **AI-Powered Recommendations** — Uses KNN algorithm to find the 5 most similar destinations
- 🗺️ **300 Indian Destinations** — Covers mountains, beaches, heritage sites, wildlife, adventure, and more
- 🎨 **Modern, Premium UI** — Dark theme with glassmorphism, gradient accents, and travel-themed animations
- ⚡ **Instant Results** — Pre-trained model loads once at startup for fast predictions
- 📱 **Responsive Design** — Works on desktop, tablet, and mobile devices
- 🔤 **Text Preprocessing** — Cleans and normalizes user input for accurate matching

---

## 📁 Project Structure

```
CA2 ML/
│
├── travel_dataset.csv              # Dataset — 300 Indian travel destinations
├── travel_recommendation.ipynb     # Jupyter Notebook — model training & EDA
│
├── app.py                          # Flask web application
├── templates/
│   ├── index.html                  # Home page (preference form)
│   └── results.html                # Results page (recommendation cards)
├── static/
│   └── style.css                   # Styling (dark theme, animations)
│
├── knn_model.pkl                   # Trained KNN model
├── scaler.pkl                      # StandardScaler (feature normalization)
├── weather_encoder.pkl             # LabelEncoder for Weather column
├── trip_type_encoder.pkl           # LabelEncoder for Trip_Type column
├── travel_data_clean.pkl           # Cleaned dataset (for place name lookups)
│
└── README.md                       # This file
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

| Component               | Technology                               |
| ----------------------- | ---------------------------------------- |
| **Machine Learning**    | scikit-learn (KNN — `NearestNeighbors`)  |
| **Data Processing**     | pandas, numpy                            |
| **Model Serialization** | pickle                                   |
| **Backend**             | Flask (Python)                           |
| **Frontend**            | HTML5, CSS3, JavaScript                  |
| **Fonts**               | Google Fonts — Pacifico, Outfit, Poppins |
| **Notebook**            | Jupyter Notebook                         |

---

## ⚙️ How It Works

```
User Input → Text Preprocessing → Label Encoding → Feature Scaling → KNN Model → Top 5 Recommendations
```

1. **User enters preferences** — budget, weather, trip type, duration, minimum rating
2. **Text preprocessing** — input is cleaned (lowercase, stripped, special chars removed)
3. **Encoding** — categorical values (weather, trip type) are converted to numbers using `LabelEncoder`
4. **Scaling** — all features are normalized using `StandardScaler` so no single feature dominates
5. **KNN prediction** — the model finds the 5 nearest neighbors (most similar destinations) using Euclidean distance
6. **Results displayed** — matching destinations are shown as ranked cards with similarity scores

---

## 🏃 How to Run

### Prerequisites

- Python 3.8+
- pip

### 1. Install Dependencies

```bash
pip install flask pandas numpy scikit-learn
```

### 2. Train the Model (if `.pkl` files are missing)

Open `travel_recommendation.ipynb` in Jupyter Notebook and run all cells. This will generate:

- `knn_model.pkl`
- `weather_encoder.pkl`
- `trip_type_encoder.pkl`
- `scaler.pkl`
- `travel_data_clean.pkl`

### 3. Run the Flask App

```bash
python app.py
```

### 4. Open in Browser

Visit: **http://127.0.0.1:5000/**

---

## 🧪 Sample Prediction

**Input:**
| Budget | Weather | Trip Type | Duration | Min Rating |
|--------|---------|-----------|----------|------------|
| ₹12,000 | Cold | Mountains | 4 days | 4.0 |

**Output:**

1. 🥇 **Pithoragarh** — ₹7,000 | Cold | Mountains | 4 days | ⭐ 4.0
2. 🥈 **Auli** — ₹10,000 | Cold | Mountains | 4 days | ⭐ 4.3
3. 🥉 **Pelling** — ₹8,000 | Cold | Mountains | 4 days | ⭐ 4.2
4. **Langza** — ₹7,500 | Cold | Nature | 4 days | ⭐ 4.1
5. **Dhankar** — ₹6,500 | Cold | Mountains | 4 days | ⭐ 4.0

---

## 📝 Why KNN?

- **Simple & intuitive** — finds destinations most similar to user preferences
- **No training overhead** — lazy learner that stores data and queries at prediction time
- **Great for recommendations** — similarity-based matching is exactly what recommendations need
- **Works well with small datasets** — 300 rows is ideal for KNN

---

## 👤 Saharsh Singh

**CA2 Machine Learning Project**

---
