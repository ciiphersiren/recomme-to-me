"""
The shared contract every algorithm in /algorithms implements.

This is what makes the comparison page possible: the Flask API and the
evaluation harness never need to know *how* an algorithm works, only that
it has a `.fit(...)`, a `.recommend(user_id, n)`, and optionally a
`.predict(user_id, movie_id)`. Add a new algorithm by subclassing this,
and it automatically plugs into /compare and the evaluation report.

Two different questions, two different methods:

- `recommend(user_id, n)` answers "what should this *person* watch next?"
  — it needs a rating history to work from, and it's what the evaluation
  harness (RMSE/Precision@K/etc, see evaluation/evaluate.py) scores
  against real held-out MovieLens users. This backs the secondary
  "research mode" page.
- `similar_to_movie(movie_id, n)` answers "what's like *this movie*?" —
  no user history required, just one seed item. This is the main app:
  someone types in a movie they like, and every algorithm shows its own
  notion of "more like this." Each algorithm's version of this method
  uses a genuinely different signal (item_cf: who-else-rated-both
  similarity; content_based: genre/tag similarity; matrix_factorization:
  nearness in the learned latent-factor space) — which is exactly the
  point of comparing them side by side.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple


class BaseRecommender(ABC):
    #: short machine-friendly id, e.g. "item_cf" — used as the API route
    #: segment and the results filename. Set on each subclass.
    name: str = "base"

    #: friendly display name for the frontend, e.g. "Item-Based Collaborative Filtering"
    display_name: str = "Base Recommender"

    @abstractmethod
    def fit(self, train_ratings, movies) -> None:
        """
        Train/prepare the model from the training split.

        train_ratings: DataFrame with columns [userId, movieId, rating, timestamp]
        movies: DataFrame with columns [movieId, title, genres, genre_list, year]
        """
        raise NotImplementedError

    @abstractmethod
    def recommend(self, user_id: int, n: int = 10,
                  exclude_seen: bool = True) -> List[Tuple[int, float]]:
        """
        Return up to n (movieId, score) pairs, highest score first.

        score's scale is algorithm-specific (predicted rating, similarity,
        PageRank mass, etc.) — it is only meaningful *within* one
        algorithm's own list, never compared numerically across algorithms.
        exclude_seen=True filters out movies the user already rated in
        the training data, since re-recommending something already watched
        is a poor experience and would also make Precision@K trivially high.
        """
        raise NotImplementedError

    def predict(self, user_id: int, movie_id: int) -> Optional[float]:
        """
        Predict this user's rating (0.5-5.0) for a specific movie, if this
        algorithm supports rating prediction (item_cf, matrix_factorization,
        hybrid). Algorithms that only rank (content_based on its own,
        popularity, association rules, etc.) leave this returning None,
        which tells the evaluation harness to skip RMSE/MAE for them
        rather than fabricate a number that isn't meaningful.
        """
        return None

    def similar_to_movie(self, movie_id: int, n: int = 10) -> List[Tuple[int, float]]:
        """
        Return up to n (movieId, score) pairs most similar to movie_id,
        highest score first, excluding movie_id itself. Every Tier 1
        algorithm overrides this with its own real notion of similarity;
        the base default returns an empty list rather than fabricating
        results for an algorithm that genuinely has no per-item signal.
        """
        return []
