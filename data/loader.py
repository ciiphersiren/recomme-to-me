"""
Loads and cleans the MovieLens ml-latest-small dataset, and builds the
train/test split that every algorithm and the evaluation module share.

Why a time-based, per-user split (not a random row split):
A random split lets a movie a user rated on Monday leak into "training" for
a rating they made the previous Friday, which never happens in real life and
quietly inflates accuracy. Instead, for each user we sort their ratings by
timestamp and hold out their most recent slice as test data. This mimics the
real task: "given what someone has rated so far, predict what they rate
next." Users with too few ratings to split meaningfully are kept entirely
in training (see MIN_RATINGS_TO_SPLIT below) — they still count for
collaborative filtering's item-similarity math, they just can't be scored.
"""

import os
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "raw", "ml-latest-small")

# A user needs at least this many ratings before we carve off a test slice
# for them. Below this, a single held-out rating makes Precision@K/Recall@K
# either 0 or 1 with no in-between — too noisy to be worth it.
MIN_RATINGS_TO_SPLIT = 5

# Fraction of each qualifying user's ratings (their most recent ones) held
# out as test data.
TEST_FRACTION = 0.2


def load_ratings() -> pd.DataFrame:
    path = os.path.join(RAW_DIR, "ratings.csv")
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    return df


def load_movies() -> pd.DataFrame:
    path = os.path.join(RAW_DIR, "movies.csv")
    df = pd.read_csv(path)
    # "genres" arrives as "Adventure|Animation|Comedy"; split into a list
    # up front so every downstream algorithm doesn't reimplement the split.
    df["genre_list"] = df["genres"].apply(
        lambda g: [] if g == "(no genres listed)" else g.split("|")
    )
    # Pull the release year out of "Toy Story (1995)" — several algorithms
    # (knowledge-based filtering, "how it works" explanations) want it as
    # a plain int rather than parsing the title every time.
    year = df["title"].str.extract(r"\((\d{4})\)\s*$")[0]
    df["year"] = pd.to_numeric(year, errors="coerce").astype("Int64")
    return df


def load_tags() -> pd.DataFrame:
    path = os.path.join(RAW_DIR, "tags.csv")
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    return df


def train_test_split(ratings: pd.DataFrame,
                      test_fraction: float = TEST_FRACTION,
                      min_ratings: int = MIN_RATINGS_TO_SPLIT):
    """
    Per-user, time-ordered split. Returns (train_df, test_df).

    For each user with >= min_ratings ratings, the most recent
    ceil(test_fraction * n) ratings become test data and the rest stay in
    train. Users below the threshold are 100% train.
    """
    train_parts = []
    test_parts = []

    for user_id, group in ratings.groupby("userId"):
        group = group.sort_values("timestamp")
        n = len(group)
        if n < min_ratings:
            train_parts.append(group)
            continue
        n_test = max(1, round(n * test_fraction))
        train_parts.append(group.iloc[: n - n_test])
        test_parts.append(group.iloc[n - n_test:])

    train_df = pd.concat(train_parts).reset_index(drop=True)
    test_df = (
        pd.concat(test_parts).reset_index(drop=True)
        if test_parts
        else ratings.iloc[0:0].copy()
    )
    return train_df, test_df


def build_user_item_matrix(ratings: pd.DataFrame):
    """
    Pivots a ratings dataframe into a dense-ish user x movie matrix
    (pandas DataFrame, users as rows, movieIds as columns, 0 = unrated).

    ml-latest-small is small enough (610 users x ~9700 movies) that a
    plain pandas pivot is fine — no need for scipy.sparse here. If this
    project ever moves to ml-25m, this is the first thing to swap out.
    """
    matrix = ratings.pivot_table(index="userId", columns="movieId", values="rating")
    return matrix.fillna(0.0)


if __name__ == "__main__":
    ratings = load_ratings()
    movies = load_movies()
    tags = load_tags()
    train, test = train_test_split(ratings)
    print(f"ratings: {len(ratings):,} rows, {ratings['userId'].nunique()} users, "
          f"{ratings['movieId'].nunique()} movies")
    print(f"movies:  {len(movies):,} rows")
    print(f"tags:    {len(tags):,} rows")
    print(f"train:   {len(train):,} rows")
    print(f"test:    {len(test):,} rows")
