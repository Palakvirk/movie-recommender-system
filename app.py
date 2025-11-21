from flask import Flask, request, jsonify
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from flask_cors import CORS  # 🔥 CORS FIX

app = Flask(__name__)
CORS(app) 

# app = Flask(__name__)

# Load CSV
movies_data = pd.read_csv("Movie_List.csv", encoding="latin-1")

# Selected features
selected_features = ['Genre', 'Year']

for feature in selected_features:
    movies_data[feature] = movies_data[feature].fillna('')

# Combine features
combined_features = movies_data['Genre'] + ' ' + movies_data['Year'].astype(str)

# TF-IDF
vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(combined_features)

# Cosine similarity
similarity = cosine_similarity(feature_vectors)


@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.get_json()
    genre_input = data.get("genre", "").lower()
    genres = [g.strip() for g in genre_input.split()]  

    # Filter movies containing that genre
    filtered = movies_data[movies_data['Genre'].str.lower().str.contains(genre_input)]

    if filtered.empty:
        return jsonify({"recommendations": []})

    recs = filtered['Title'].head(7).tolist()

    return jsonify({"recommendations": recs})


if __name__ == "__main__":
    app.run(debug=True)
