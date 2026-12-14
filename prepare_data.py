"""Download, clean, and merge real Netflix Movies & TV Shows datasets."""

from __future__ import annotations

import ast
from io import BytesIO
from pathlib import Path
import re
import numpy as np
import pandas as pd
import requests

TITLES_URL = (
    "https://raw.githubusercontent.com/amirtds/kaggle-netflix-tv-shows-and-movies/"
    "main/titles.csv"
)
CREDITS_FALLBACK_URL = (
    "https://raw.githubusercontent.com/prasertcbs/basic-dataset/master/netflix_titles.csv"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CATALOG_CSV_PATH = DATA_DIR / "netflix_catalog.csv"


def _parse_list_col(val: object) -> list[str]:
    if pd.isna(val):
        return []
    text = str(val).strip()
    if text.startswith("["):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [x.strip() for x in text.split(",") if x.strip()]


def _norm_title(title: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(title).lower())


def prepare_netflix_catalog(force: bool = False) -> pd.DataFrame:
    """Load cached catalog CSV or download and merge real Netflix datasets."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not force and CATALOG_CSV_PATH.exists():
        return pd.read_csv(CATALOG_CSV_PATH)

    r_main = requests.get(TITLES_URL, timeout=45)
    r_main.raise_for_status()
    df = pd.read_csv(BytesIO(r_main.content))

    # Optional enrichment for director & cast from second real Netflix dataset
    director_map: dict[tuple[str, int], str] = {}
    cast_map: dict[tuple[str, int], str] = {}
    try:
        r_meta = requests.get(CREDITS_FALLBACK_URL, timeout=30)
        if r_meta.ok:
            meta_df = pd.read_csv(BytesIO(r_meta.content))
            for _, row in meta_df.iterrows():
                key = (_norm_title(row.get("title", "")), int(row.get("release_year", 0) or 0))
                if pd.notna(row.get("director")):
                    director_map[key] = str(row["director"]).strip()
                if pd.notna(row.get("cast")):
                    cast_map[key] = str(row["cast"]).strip()
    except Exception:
        pass

    work = df.dropna(subset=["title", "description"]).copy()
    work["title"] = work["title"].astype(str).str.strip()
    work["type"] = work["type"].fillna("MOVIE").astype(str).str.upper().str.strip()
    work["release_year"] = pd.to_numeric(work["release_year"], errors="coerce").fillna(2020).astype(int)
    work["runtime"] = pd.to_numeric(work["runtime"], errors="coerce").fillna(90).astype(int)
    work["age_certification"] = work["age_certification"].fillna("NR").astype(str).str.strip()
    work["description"] = work["description"].astype(str).str.strip()

    work["genres_list"] = work["genres"].apply(_parse_list_col)
    work["genres_clean"] = work["genres_list"].apply(lambda gs: ", ".join(g.title() for g in gs) if gs else "General")

    work["countries_list"] = work["production_countries"].apply(_parse_list_col)
    work["countries_clean"] = work["countries_list"].apply(lambda cs: ", ".join(cs) if cs else "Unknown")

    work["imdb_score"] = pd.to_numeric(work["imdb_score"], errors="coerce")
    work["imdb_votes"] = pd.to_numeric(work["imdb_votes"], errors="coerce").fillna(0.0)
    work["tmdb_popularity"] = pd.to_numeric(work["tmdb_popularity"], errors="coerce").fillna(0.0)

    # Fill missing IMDb scores with type median so every title has a clean numeric rating
    global_mean = float(work["imdb_score"].mean()) if work["imdb_score"].notna().any() else 6.5
    work["imdb_score"] = work["imdb_score"].fillna(round(global_mean, 1))

    # Bayesian weighted IMDb rating (m = 70th percentile vote threshold)
    m_votes = float(work["imdb_votes"].quantile(0.70)) or 1000.0
    v = work["imdb_votes"]
    r = work["imdb_score"]
    work["weighted_rating"] = ((v / (v + m_votes)) * r + (m_votes / (v + m_votes)) * global_mean).round(2)

    # Normalize popularity + rating into a [0, 1] quality prior
    pop_log = np.log1p(work["tmdb_popularity"].clip(lower=0))
    pop_norm = (pop_log - pop_log.min()) / max(float(pop_log.max() - pop_log.min()), 1e-6)
    rat_norm = (work["weighted_rating"] - work["weighted_rating"].min()) / max(
        float(work["weighted_rating"].max() - work["weighted_rating"].min()), 1e-6
    )
    work["quality_score"] = (0.55 * rat_norm + 0.45 * pop_norm).round(4)

    # Enrich director & cast where available
    keys = [(_norm_title(t), int(y)) for t, y in zip(work["title"], work["release_year"])]
    work["director"] = [director_map.get(k, "") for k in keys]
    work["cast"] = [cast_map.get(k, "") for k in keys]

    keep_cols = [
        "id",
        "title",
        "type",
        "release_year",
        "runtime",
        "age_certification",
        "genres_clean",
        "countries_clean",
        "director",
        "cast",
        "imdb_score",
        "imdb_votes",
        "weighted_rating",
        "tmdb_popularity",
        "quality_score",
        "description",
    ]
    out = work[keep_cols].drop_duplicates(subset=["title", "type", "release_year"]).reset_index(drop=True)
    out.to_csv(CATALOG_CSV_PATH, index=False)
    return out


if __name__ == "__main__":
    catalog = prepare_netflix_catalog(force=True)
    print(f"Prepared catalog rows: {len(catalog):,}")
    print("Type counts:", catalog["type"].value_counts().to_dict())
    print("With director/cast enriched:", int((catalog["director"] != "").sum()))
    print("Mean IMDb score:", round(float(catalog["imdb_score"].mean()), 2))
