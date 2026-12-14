"""Automated API and ML recommender tests for StreamMatch AI (Netflix Recommendation System)."""

from fastapi.testclient import TestClient
from app import app


def test_health_catalog_and_analytics():
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        body = h.json()
        assert body["status"] == "ok"
        assert body["totalTitles"] > 5000
        assert body["metrics"]["genreHitAt5"] > 0.90

        cat = client.get("/api/catalog?type_filter=MOVIE&min_imdb=7.0&limit=10")
        assert cat.status_code == 200
        assert len(cat.json()["items"]) == 10

        ana = client.get("/api/analytics")
        assert ana.status_code == 200
        a = ana.json()
        assert len(a["topGenres"]) == 10
        assert len(a["clusters"]) == 8


def test_title_mood_and_watchlist_recommenders():
    with TestClient(app) as client:
        rec = client.get("/api/recommend/title?title=Stranger%20Things&top_k=5")
        assert rec.status_code == 200
        r = rec.json()
        assert r["seed"]["title"] == "Stranger Things"
        assert len(r["recommendations"]) == 5

        mood = client.post(
            "/api/recommend/mood",
            json={"query": "dark sci-fi mystery time travel", "min_imdb": 6.5, "top_k": 6},
        )
        assert mood.status_code == 200
        assert len(mood.json()["recommendations"]) == 6

        seed_id = r["seed"]["id"]
        wl = client.post("/api/recommend/watchlist", json={"title_ids": [seed_id], "top_k": 5})
        assert wl.status_code == 200
        assert len(wl.json()["recommendations"]) == 5
