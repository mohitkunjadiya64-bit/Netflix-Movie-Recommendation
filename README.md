# StreamMatch AI — Netflix Movie & TV Show Recommendation System

A full-stack hybrid Machine Learning recommendation engine built with **FastAPI**, **scikit-learn**, **pandas**, and **Chart.js** on **5,788 real Netflix movies & TV shows** (`3,751` movies and `2,037` series) enriched with IMDb ratings, TMDB popularity, genres, cast, and directors.

## ML Architecture & Capabilities

1. **Hybrid Content + Quality Recommender (`TfidfVectorizer` + Bayesian IMDb Prior)**
   - Constructs weighted metadata & plot feature soups (3x genres, 2x director, top cast, production country, media type, and plot description) using a **20,000-feature n-gram TF-IDF** representation.
   - Blends cosine similarity with a Bayesian-weighted IMDb rating + TMDB popularity prior (adjustable live in the UI).
2. **Semantic Mood & Plot Search (`TruncatedSVD` LSA Embeddings)**
   - Projects TF-IDF vectors into a **120-dimensional Latent Semantic Analysis (LSA)** space to support natural-language mood/plot queries (e.g., *"dark psychological mystery with time travel"*).
3. **Personalized Watchlist Taste Vector (`For You`)**
   - Averages the TF-IDF taste vectors of titles liked by the user to generate personalized unseen recommendations.
4. **Thematic Discovery Clustering (`KMeans`, k=8)**
   - Groups the Netflix catalog into 8 AI taste clusters on normalized LSA embeddings.
5. **Offline Evaluation**
   - **Genre Hit@5**: `99.7%` across 349 sampled queries
   - **Genre Precision@5**: `96.5%`
   - **Catalog Coverage@5**: `21.7%`

## Project Structure

```text
Netflix-Movie-Recommendation/
├── app.py                # FastAPI REST API & static UI server
├── prepare_data.py       # Downloads, merges, and cleans real Netflix datasets
├── recommender.py        # TF-IDF, TruncatedSVD LSA, KMeans & evaluation pipeline
├── requirements.txt      # Python dependencies
├── data/
│   └── netflix_catalog.csv
├── models/
│   └── recommender_metrics.json
├── static/
│   ├── index.html
│   ├── styles.css
│   └── app.js
└── tests/
    └── test_app.py
```

## Quickstart

```bash
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8001 --reload
```

Open **http://127.0.0.1:8001** in your browser.

## Tests

```bash
pytest -v
```
