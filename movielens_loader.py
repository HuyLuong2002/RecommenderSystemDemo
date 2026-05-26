import os
import pandas as pd


def _find_data_dir(base_dir="data"):
    # Return the expected MovieLens 10M folder path directly
    return os.path.join(base_dir, "ml-10M100K")


def load_movielens_10m(data_dir="data"):
    d = _find_data_dir(data_dir)

    # Prefer CSV files if they exist (created by convert_dat_to_csv.py)
    ratings_csv = os.path.join(d, "ratings.csv")
    movies_csv = os.path.join(d, "movies.csv")

    if os.path.exists(ratings_csv) and os.path.exists(movies_csv):
        ratings = pd.read_csv(ratings_csv, encoding="utf-8")
        movies = pd.read_csv(movies_csv, encoding="utf-8")
        # Expect ratings columns: userId,movieId,rating,timestamp
        # Expect movies columns: movieId,title,genres
        merged = ratings.merge(movies, on="movieId", how="left")
        df = merged[["userId", "title", "rating"]].rename(
            columns={"userId": "user", "title": "item"}
        )
        return df

    # Fallback to .dat files (original format)
    ratings_path = os.path.join(d, "ml-10M100K", "ratings.dat")
    # Common zip extracts contain ml-10M100K/ or ml-10M/ratings.dat directly
    if not os.path.exists(ratings_path):
        # try direct paths
        candidates = [
            os.path.join(d, "ratings.dat"),
            os.path.join(d, "ml-10M100K", "ratings.dat"),
            os.path.join(d, "ml-10m", "ratings.dat"),
        ]
        found = None
        for c in candidates:
            if os.path.exists(c):
                found = c
                break
        if found is None:
            raise FileNotFoundError(
                "ratings.dat not found under data directory. Run download script first."
            )
        ratings_path = found

    # movies.dat
    movies_path = None
    for name in ("movies.dat", os.path.join("ml-10M100K", "movies.dat")):
        p = os.path.join(os.path.dirname(ratings_path), name)
        if os.path.exists(p):
            movies_path = p
            break
    if movies_path is None:
        # try sibling locations
        movies_path = os.path.join(d, "movies.dat")
        if not os.path.exists(movies_path):
            raise FileNotFoundError(
                "movies.dat not found. Ensure dataset is extracted."
            )

    # ratings format: UserID::MovieID::Rating::Timestamp
    ratings = pd.read_csv(ratings_path, sep="::", engine="python", names=["userId", "movieId", "rating", "timestamp"])  # type: ignore

    # movies format: MovieID::Title::Genres
    movies = pd.read_csv(movies_path, sep="::", engine="python", names=["movieId", "title", "genres"], encoding="latin-1")  # type: ignore

    # Merge to get titles
    merged = ratings.merge(movies, on="movieId", how="left")
    df = merged[["userId", "title", "rating"]].rename(
        columns={"userId": "user", "title": "item"}
    )
    return df
