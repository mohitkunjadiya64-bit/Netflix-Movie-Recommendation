"""FastAPI backend for the Netflix Movie & TV Show Recommendation System."""

from __future__ import annotations

from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from recommender import (
    _format_item,
    load_or_train_recommender,
    recommend_by_mood,
    recommend_from_watchlist,
    recommend_similar_titles,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

bundle_state: dict[str, Any] = {}


class MoodRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=300)
    type_filter: str = Field(default="ALL")
    min_imdb: float = Field(default=0.0, ge=0.0, le=10.0)
    top_k: int = Field(default=12, ge=1, le=30)


class WatchlistRequest(BaseModel):
    title_ids: list[str] = Field(..., min_length=1, max_length=30)
    top_k: int = Field(default=12, ge=1, le=30)


@asynccontextmanager
async def lifespan(_: FastAPI):
    bundle_state.update(load_or_train_recommender())
    yield


app = FastAPI(
    title="Netflix Hybrid Movie & TV Recommendation API",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _catalog() -> pd.DataFrame:
    if "catalog" not in bundle_state:
        raise HTTPException(status_code=500, detail="Recommender model not loaded.")
    return bundle_state["catalog"]


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    df = _catalog()
    return {
        "status": "ok",
        "totalTitles": int(len(df)),
        "movies": int((df["type"] == "MOVIE").sum()),
        "shows": int((df["type"] == "SHOW").sum()),
        "meanImdb": round(float(df["imdb_score"].mean()), 2),
        "metrics": bundle_state.get("metrics", {}),
    }


@app.get("/api/catalog")
def get_catalog(
    type_filter: str = Query("ALL", pattern="^(ALL|MOVIE|SHOW)$"),
    genre: str = Query("All"),
    min_imdb: float = Query(0.0, ge=0.0, le=10.0),
    search: str = Query(""),
    sort: str = Query("popular", pattern="^(popular|imdb|recent)$"),
    limit: int = Query(24, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    df = _catalog()
    work = df[df["imdb_score"] >= min_imdb]

    if type_filter != "ALL":
        work = work[work["type"] == type_filter]
    if genre != "All":
        work = work[work["genres_clean"].str.lower().str.contains(genre.lower(), regex=False)]
    if search.strip():
        q = search.strip().lower()
        work = work[
            work["title"].str.lower().str.contains(q, regex=False)
            | work["description"].str.lower().str.contains(q, regex=False)
            | work["genres_clean"].str.lower().str.contains(q, regex=False)
            | work["cast"].str.lower().str.contains(q, regex=False)
        ]

    if sort == "imdb":
        work = work.sort_values(["weighted_rating", "imdb_votes"], ascending=[False, False])
    elif sort == "recent":
        work = work.sort_values(["release_year", "quality_score"], ascending=[False, False])
    else:
        work = work.sort_values(["quality_score", "tmdb_popularity"], ascending=[False, False])

    total = int(len(work))
    page = work.iloc[offset : offset + limit]

    all_genres: Counter[str] = Counter()
    for g_str in df["genres_clean"]:
        for g in str(g_str).split(","):
            clean = g.strip()
            if clean and clean != "General":
                all_genres[clean] += 1

    return {
        "total": total,
        "genres": ["All", *[g for g, _ in all_genres.most_common(20)]],
        "items": [_format_item(row) for _, row in page.iterrows()],
    }


@app.get("/api/titles/suggest")
def suggest_titles(q: str = Query("", min_length=1)) -> list[dict[str, Any]]:
    df = _catalog()
    query = q.strip().lower()
    matches = df[df["title"].str.lower().str.contains(query, regex=False)].sort_values("quality_score", ascending=False).head(12)
    return [
        {"id": str(r["id"]), "title": str(r["title"]), "type": str(r["type"]), "releaseYear": int(r["release_year"]), "imdbScore": float(r["imdb_score"])}
        for _, r in matches.iterrows()
    ]


@app.get("/api/recommend/title")
def recommend_title(
    title: str = Query(..., min_length=1),
    top_k: int = Query(10, ge=1, le=24),
    same_type_only: bool = Query(False),
    quality_weight: float = Query(0.2, ge=0.0, le=0.5),
) -> dict[str, Any]:
    try:
        return recommend_similar_titles(
            bundle_state,
            query_title=title,
            top_k=top_k,
            same_type_only=same_type_only,
            quality_weight=quality_weight,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/recommend/mood")
def recommend_mood(payload: MoodRequest) -> dict[str, Any]:
    recs = recommend_by_mood(
        bundle_state,
        mood_query=payload.query,
        type_filter=payload.type_filter,
        min_imdb=payload.min_imdb,
        top_k=payload.top_k,
    )
    return {"query": payload.query, "recommendations": recs}


@app.post("/api/recommend/watchlist")
def recommend_watchlist(payload: WatchlistRequest) -> dict[str, Any]:
    try:
        recs = recommend_from_watchlist(bundle_state, title_ids=payload.title_ids, top_k=payload.top_k)
        return {"likedCount": len(payload.title_ids), "recommendations": recs}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/analytics")
def get_analytics() -> dict[str, Any]:
    df = _catalog()

    genre_counts: Counter[str] = Counter()
    for g_str in df["genres_clean"]:
        for g in str(g_str).split(","):
            clean = g.strip()
            if clean and clean != "General":
                genre_counts[clean] += 1

    recent_df = df[df["release_year"] >= 2010]
    by_year = (
        recent_df.groupby(["release_year", "type"], as_index=False)["id"]
        .count()
        .pivot(index="release_year", columns="type", values="id")
        .fillna(0)
        .reset_index()
        .sort_values("release_year")
    )

    imdb_bins = pd.cut(df["imdb_score"], bins=[0, 4, 5, 6, 7, 8, 10], labels=["<4", "4-5", "5-6", "6-7", "7-8", "8+"])
    dist = imdb_bins.value_counts().sort_index()

    return {
        "metrics": bundle_state.get("metrics", {}),
        "clusters": bundle_state.get("cluster_summaries", []),
        "topGenres": [{"genre": g, "count": int(c)} for g, c in genre_counts.most_common(10)],
        "yearTrend": [
            {
                "year": int(r["release_year"]),
                "movies": int(r.get("MOVIE", 0)),
                "shows": int(r.get("SHOW", 0)),
            }
            for _, r in by_year.iterrows()
        ],
        "imdbDistribution": [{"bucket": str(k), "count": int(v)} for k, v in dist.items()],
    }
