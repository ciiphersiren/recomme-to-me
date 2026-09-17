"""
Content-based filtering.

Instead of "users like you also liked...", this algorithm asks "this movie
is textually similar to movies you already liked." Each movie is turned
into a short "document" of its genres plus every tag anyone has ever
attached to it (e.g. "dark hilarious quirky Comedy Drama"), and TF-IDF
turns that document into a vector where rarer, more distinctive terms
(a niche tag like "time-travel") count for more than common ones
(the genre "Drama", which half the catalog has).

A user's taste profile is just the (rating-weighted) average of the
vectors of movies they've rated — liked movies pull the profile toward
their genres/tags, disliked movies push it away. Recommending is then
"which unseen movies point in the same direction as this user's profile?"
(cosine similarity).

Why this algorithm exists alongside item_cf: it has the opposite failure
mode. Item-CF can't recommend a brand-new movie with zero ratings (no
co-rating signal yet) but content-based can, on genre/tag alone — that's
exactly why the hybrid algorithm blends the two. Content-based's own
weakness is the flip side: it can only ever recommend things that *look*
like what a user already watches, so it never surfaces a genuine
"different genre, but you'd love it" surprise the way collaborative
filtering sometimes can.

predict() is deliberately left unimplemented (returns None, the
BaseRecommender default) — a cosine similarity score isn't on the same
0.5-5 scale as a star rating, and rescaling it would fabricate precision
this algorithm doesn't have. It's evaluated on ranking quality
(Precision@K/Recall@K/coverage/diversity), not RMSE/MAE.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from algorithms.base import BaseRecommender
from data.loader import load_tags

TOP_K_NEIGHBORS = 30
LIKE_THRESHOLD = 3.5  # ratings at/above this pull the profile toward a movie's content


class ContentBasedRecommender(BaseRecommender):
    name = "content_based"
    display_name = "Content-Based Filtering (TF-IDF)"

    def __init__(self, top_k_neighbors: int = TOP_K_NEIGHBORS):
        self.top_k_neighbors = top_k_neighbors
        self.movie_ids: List[int] = []
        self.movie_index: Dict[int, int] = {}
        self.tfidf_matrix = None  # sparse, movies x vocab, L2-normalized rows
        self.user_ratings: Dict[int, Dict[int, float]] = {}
        self.popularity_rank: List[int] = []

    def _build_documents(self, movies: pd.DataFrame) -> List[str]:
        tags = load_tags()
        tags_by_movie = (
            tags.groupby("movieId")["tag"]
            .apply(lambda vals: " ".join(str(v).lower().replace(" ", "_") for v in vals))
            .to_dict()
        )

        docs = []
        for _, row in movies.iterrows():
            genre_tokens = " ".join(row["genre_list"]) if row["genre_list"] else ""
            # genres repeated 3x so they carry comparable weight to the
            # (often larger) pool of free-text tags for the same movie
            genre_tokens = (genre_tokens + " ") * 3
            tag_tokens = tags_by_movie.get(row["movieId"], "")
            docs.append(f"{genre_tokens} {tag_tokens}".strip())
        return docs

    def fit(self, train_ratings: pd.DataFrame, movies: pd.DataFrame) -> None:
        self.movie_ids = list(movies["movieId"])
        self.movie_index = {m: i for i, m in enumerate(self.movie_ids)}

        documents = self._build_documents(movies)
        vectorizer = TfidfVectorizer(min_df=1, token_pattern=r"(?u)\b\w[\w-]+\b")
        self.tfidf_matrix = vectorizer.fit_transform(documents)  # already L2-normalized rows

        self.user_ratings = (
            train_ratings.groupby("userId")
            .apply(lambda g: dict(zip(g["movieId"], g["rating"])), include_groups=False)
            .to_dict()
        )
        self.popularity_rank = list(
            train_ratings.groupby("movieId")["rating"].count().sort_values(ascending=False).index
        )

    def _user_profile(self, user_id: int):
        rated = self.user_ratings.get(user_id, {})
        if not rated:
            return None

        rows, weights = [], []
        for movie_id, rating in rated.items():
            idx = self.movie_index.get(movie_id)
            if idx is None:
                continue
            rows.append(idx)
            weights.append(rating - LIKE_THRESHOLD)  # signed: dislikes push away

        if not rows or not any(w != 0 for w in weights):
            return None

        weights = np.array(weights, dtype=np.float32).reshape(-1, 1)
        vectors = self.tfidf_matrix[rows]
        profile = vectors.multiply(weights).sum(axis=0)
        profile = np.asarray(profile)
        norm = np.linalg.norm(profile)
        if norm == 0:
            return None
        return profile / norm

    def recommend(self, user_id: int, n: int = 10,
                   exclude_seen: bool = True) -> List[Tuple[int, float]]:
        seen = set(self.user_ratings.get(user_id, {}).keys()) if exclude_seen else set()
        profile = self._user_profile(user_id)

        if profile is None:
            # Cold start: no ratings (or a profile that cancels out to zero)
            # to build a taste vector from — fall back to catalog popularity.
            results = []
            for m in self.popularity_rank:
                if m not in seen:
                    results.append((m, 0.0))
                if len(results) == n:
                    break
            return results

        scores = (self.tfidf_matrix @ profile.T).ravel()
        order = np.argsort(-scores)

        results = []
        for idx in order:
            movie_id = self.movie_ids[idx]
            if movie_id in seen:
                continue
            results.append((movie_id, float(scores[idx])))
            if len(results) == n:
                break
        return results

    def similar_to_movie(self, movie_id: int, n: int = 10) -> List[Tuple[int, float]]:
        """
        The most natural fit of any algorithm here: content-based already
        represents every movie as a TF-IDF vector, so "similar movies" is
        just cosine similarity between the seed movie's own vector and
        everyone else's — no user profile involved at all. Works even for
        a movie with zero ratings, since it only needs genres/tags.
        """
        idx = self.movie_index.get(movie_id)
        if idx is None:
            return []

        seed_vector = self.tfidf_matrix[idx]
        scores = (self.tfidf_matrix @ seed_vector.T).toarray().ravel()
        order = np.argsort(-scores)

        results = []
        for i in order:
            if i == idx:
                continue
            candidate_id = self.movie_ids[i]
            results.append((candidate_id, float(scores[i])))
            if len(results) == n:
                break
        return results
