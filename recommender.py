"""Hybrid ML Recommendation Engine for Netflix Movies & TV Shows."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import linear_kernel
from sklearn.preprocessing import Normalizer

from prepare_data import prepare_netflix_catalog

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "netflix_recommender.joblib"
METRICS_PATH = MODEL_DIR / "recommender_metrics.json"


def _build_feature_soup(df: pd.DataFrame) -> list[str]:
    """Create weighted text representations combining genres, director, cast, country, and plot."""
    soups: list[str] = []
    for _, row in df.iterrows():
        genres = str(row.get("genres_clean", "")).replace(",", " ")
        director = str(row.get("director", "")).replace(",", " ")
        cast_items = [c.strip().replace(" ", "_") for c in str(row.get("cast", "")).split(",")[:4] if c.strip()]
        director_tokens = [d.strip().replace(" ", "_") for d in director.split() if d.strip()]
        country = str(row.get("countries_clean", "")).replace(",", " ")
        media_type = str(row.get("type", ""))
        desc = str(row.get("description", ""))
        soup = " ".join(
            [
                genres, genres, genres,
                " ".join(director_tokens), " ".join(director_tokens),
                " ".join(cast_items),
                country,
                media_type,
                desc,
            ]
        )
        soups.append(soup)
    return soups


def _genre_set(genres_str: object) -> set[str]:
    return {g.strip().lower() for g in str(genres_str).split(",") if g.strip() and g.strip().lower() != "general"}


def _evaluate_recommender(
    df: pd.DataFrame,
    tfidf_matrix: Any,
    sample_size: int = 350,
) -> dict[str, Any]:
    """Evaluate Genre Hit@5, Genre Precision@5, and Catalog Coverage on a deterministic sample."""
    rng = np.random.default_rng(42)
    n = len(df)
    idx_sample = rng.choice(n, size=min(sample_size, n), replace=False)

    genre_sets = [_genre_set(g) for g in df["genres_clean"]]
    hits = 0
    precisions: list[float] = []
    recommended_pool: set[int] = set()

    sample_mat = tfidf_matrix[idx_sample]
    sim_block = linear_kernel(sample_mat, tfidf_matrix)

    for row_i, query_idx in enumerate(idx_sample):
        q_genres = genre_sets[query_idx]
        if not q_genres:
            continue
        sims = sim_block[row_i].copy()
        sims[query_idx] = -1.0
        top5 = np.argpartition(sims, -5)[-5:]
        top5 = top5[np.argsort(sims[top5])[::-1]]

        overlap_counts = [1 if (q_genres & genre_sets[j]) else 0 for j in top5]
        if any(overlap_counts):
            hits += 1
        precisions.append(sum(overlap_counts) / 5.0)
        recommended_pool.update(int(j) for j in top5)

    valid_queries = max(len(precisions), 1)
    return {
        "evaluatedQueries": int(len(precisions)),
        "genreHitAt5": round(hits / valid_queries, 4),
        "genrePrecisionAt5": round(float(np.mean(precisions)) if precisions else 0.0, 4),
        "catalogCoveragePct": round(len(recommended_pool) / max(n, 1) * 100.0, 2),
    }


def train_recommender(df: pd.DataFrame | None = None) -> dict[str, Any]:
    """Fit TF-IDF, TruncatedSVD (LSA), and KMeans taste clusters on the Netflix catalog."""
    catalog = df if df is not None else prepare_netflix_catalog()
    catalog = catalog.fillna({"director": "", "cast": "", "genres_clean": "General", "countries_clean": "Unknown"}).reset_index(drop=True)

    soups = _build_feature_soup(catalog)
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=20_000,
        min_df=2,
        stop_words="english",
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(soups)

    n_comp = min(120, max(tfidf_matrix.shape[1] - 1, 2))
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    normalizer = Normalizer(copy=False)
    lsa_raw = svd.fit_transform(tfidf_matrix)
    lsa_embeddings = normalizer.fit_transform(lsa_raw)
    explained_var = round(float(svd.explained_variance_ratio_.sum() * 100.0), 2)

    # Thematic Taste Clustering
    n_clusters = min(8, len(catalog))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(lsa_embeddings)
    sil = float(silhouette_score(lsa_embeddings, cluster_ids, sample_size=min(2500, len(catalog)), random_state=42)) if n_clusters > 1 else 0.0

    catalog["cluster_id"] = cluster_ids
    cluster_names: dict[int, str] = {}
    cluster_summaries: list[dict[str, Any]] = []
    for cid in range(n_clusters):
        sub = catalog[catalog["cluster_id"] == cid]
        all_genres: list[str] = []
        for g_str in sub["genres_clean"]:
            all_genres.extend([g.strip() for g in str(g_str).split(",") if g.strip() and g.strip() != "General"])
        top_g = [g for g, _ in Counter(all_genres).most_common(2)]
        label = " & ".join(top_g) if top_g else f"Cluster {cid + 1}"
        cluster_names[cid] = label
        cluster_summaries.append(
            {
                "clusterId": cid,
                "name": label,
                "count": int(len(sub)),
                "avgImdb": round(float(sub["imdb_score"].mean()), 2),
                "sampleTitles": sub.sort_values("quality_score", ascending=False)["title"].head(3).tolist(),
            }
        )

    catalog["cluster_name"] = catalog["cluster_id"].map(cluster_names)
    eval_metrics = _evaluate_recommender(catalog, tfidf_matrix)
    eval_metrics.update(
        {
            "catalogSize": int(len(catalog)),
            "vocabularySize": int(len(vectorizer.vocabulary_)),
            "lsaComponents": int(n_comp),
            "lsaExplainedVariancePct": explained_var,
            "clusterCount": int(n_clusters),
            "clusterSilhouette": round(sil, 4),
        }
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "catalog": catalog,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "svd": svd,
        "normalizer": normalizer,
        "lsa_embeddings": lsa_embeddings,
        "cluster_summaries": cluster_summaries,
        "metrics": eval_metrics,
    }
    joblib.dump(bundle, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({"metrics": eval_metrics, "clusters": cluster_summaries}, indent=2), encoding="utf-8")
    return bundle


def load_or_train_recommender() -> dict[str, Any]:
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train_recommender()


def _format_item(row: pd.Series, match_pct: float | None = None, reason: str | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": str(row["id"]),
        "title": str(row["title"]),
        "type": str(row["type"]),
        "releaseYear": int(row["release_year"]),
        "runtime": int(row["runtime"]),
        "ageCertification": str(row["age_certification"]),
        "genres": str(row["genres_clean"]),
        "countries": str(row["countries_clean"]),
        "director": str(row["director"]) if pd.notna(row["director"]) else "",
        "cast": str(row["cast"]) if pd.notna(row["cast"]) else "",
        "imdbScore": float(row["imdb_score"]),
        "imdbVotes": int(row["imdb_votes"]),
        "weightedRating": float(row["weighted_rating"]),
        "tmdbPopularity": round(float(row["tmdb_popularity"]), 1),
        "clusterName": str(row.get("cluster_name", "")),
        "description": str(row["description"]),
    }
    if match_pct is not None:
        item["matchPct"] = round(float(match_pct), 1)
    if reason is not None:
        item["reason"] = reason
    return item


def recommend_similar_titles(
    bundle: dict[str, Any],
    query_title: str,
    top_k: int = 10,
    same_type_only: bool = False,
    quality_weight: float = 0.2,
) -> dict[str, Any]:
    """Return Top-K hybrid recommendations similar to a given Netflix title."""
    catalog: pd.DataFrame = bundle["catalog"]
    tfidf_matrix = bundle["tfidf_matrix"]

    exact = catalog[catalog["title"].str.lower() == query_title.strip().lower()]
    if exact.empty:
        partial = catalog[catalog["title"].str.lower().str.contains(query_title.strip().lower(), regex=False)]
        if partial.empty:
            raise KeyError(f"Title '{query_title}' not found in catalog.")
        idx = int(partial.sort_values("quality_score", ascending=False).index[0])
    else:
        idx = int(exact.index[0])

    seed_row = catalog.loc[idx]
    seed_genres = _genre_set(seed_row["genres_clean"])

    sims = linear_kernel(tfidf_matrix[idx], tfidf_matrix).ravel()
    quality = catalog["quality_score"].to_numpy(dtype=float)
    w_q = float(np.clip(quality_weight, 0.0, 0.5))
    hybrid = (1.0 - w_q) * sims + w_q * quality
    hybrid[idx] = -1.0

    if same_type_only:
        mask = (catalog["type"] == seed_row["type"]).to_numpy()
        hybrid[~mask] = -1.0

    top_indices = np.argpartition(hybrid, -top_k)[-top_k:]
    top_indices = top_indices[np.argsort(hybrid[top_indices])[::-1]]

    results = []
    for rec_idx in top_indices:
        if hybrid[rec_idx] < 0:
            continue
        r_row = catalog.loc[int(rec_idx)]
        shared = sorted(seed_genres & _genre_set(r_row["genres_clean"]))
        if shared:
            reason = f"Shared genres: {', '.join(g.title() for g in shared[:3])}"
        elif str(r_row.get("cluster_name", "")) == str(seed_row.get("cluster_name", "")):
            reason = f"Same AI cluster: {r_row.get('cluster_name', '')}"
        else:
            reason = "Similar plot & metadata profile"
        match_score = min(max(float(sims[rec_idx]) * 100.0 + 35.0, 42.0), 99.0)
        results.append(_format_item(r_row, match_pct=match_score, reason=reason))

    return {
        "seed": _format_item(seed_row),
        "recommendations": results,
    }


def recommend_by_mood(
    bundle: dict[str, Any],
    mood_query: str,
    type_filter: str = "ALL",
    min_imdb: float = 0.0,
    top_k: int = 12,
) -> list[dict[str, Any]]:
    """Recommend titles from natural-language mood/plot descriptions using TF-IDF + LSA."""
    catalog: pd.DataFrame = bundle["catalog"]
    q_tfidf = bundle["vectorizer"].transform([mood_query])
    q_lsa = bundle["normalizer"].transform(bundle["svd"].transform(q_tfidf))

    lex_sim = linear_kernel(q_tfidf, bundle["tfidf_matrix"]).ravel()
    sem_sim = (q_lsa @ bundle["lsa_embeddings"].T).ravel()
    quality = catalog["quality_score"].to_numpy(dtype=float)
    score = 0.50 * lex_sim + 0.35 * np.clip(sem_sim, 0, None) + 0.15 * quality

    mask = (catalog["imdb_score"] >= min_imdb).to_numpy()
    if type_filter.upper() in {"MOVIE", "SHOW"}:
        mask &= (catalog["type"] == type_filter.upper()).to_numpy()
    score[~mask] = -1.0

    top_indices = np.argpartition(score, -top_k)[-top_k:]
    top_indices = top_indices[np.argsort(score[top_indices])[::-1]]

    out = []
    for rec_idx in top_indices:
        if score[rec_idx] < 0:
            continue
        r_row = catalog.loc[int(rec_idx)]
        match_pct = min(max(float(0.55 * lex_sim[rec_idx] + 0.45 * max(sem_sim[rec_idx], 0)) * 115.0 + 30.0, 45.0), 98.5)
        out.append(_format_item(r_row, match_pct=match_pct, reason=f"Matched vibe & theme in {r_row['cluster_name']}"))
    return out


def recommend_from_watchlist(
    bundle: dict[str, Any],
    title_ids: list[str],
    top_k: int = 12,
) -> list[dict[str, Any]]:
    """Build a personalized user taste vector from liked title IDs and recommend unseen matches."""
    catalog: pd.DataFrame = bundle["catalog"]
    liked_mask = catalog["id"].isin(title_ids).to_numpy()
    if not liked_mask.any():
        raise ValueError("None of the provided watchlist IDs were found in the catalog.")

    liked_indices = np.where(liked_mask)[0]
    user_vec = np.asarray(bundle["tfidf_matrix"][liked_indices].mean(axis=0))
    sims = linear_kernel(user_vec, bundle["tfidf_matrix"]).ravel()
    score = 0.80 * sims + 0.20 * catalog["quality_score"].to_numpy(dtype=float)
    score[liked_indices] = -1.0

    top_indices = np.argpartition(score, -top_k)[-top_k:]
    top_indices = top_indices[np.argsort(score[top_indices])[::-1]]

    liked_genres = set()
    for i in liked_indices:
        liked_genres.update(_genre_set(catalog.loc[int(i), "genres_clean"]))

    results = []
    for rec_idx in top_indices:
        if score[rec_idx] < 0:
            continue
        r_row = catalog.loc[int(rec_idx)]
        shared = sorted(liked_genres & _genre_set(r_row["genres_clean"]))
        reason = f"Fits your taste ({', '.join(g.title() for g in shared[:2])})" if shared else "Matches your watchlist profile"
        match_pct = min(max(float(sims[rec_idx]) * 120.0 + 40.0, 50.0), 99.0)
        results.append(_format_item(r_row, match_pct=match_pct, reason=reason))
    return results


if __name__ == "__main__":
    trained = train_recommender()
    print("Metrics:", json.dumps(trained["metrics"], indent=2))
    sample = recommend_similar_titles(trained, "Stranger Things", top_k=5)
    print("Seed:", sample["seed"]["title"])
    for r in sample["recommendations"]:
        print(f" - {r['title']} ({r['releaseYear']}, IMDb {r['imdbScore']}) [{r['matchPct']}%] -> {r['reason']}")
