"""
Hybrid: a tunable weighted blend of item-based collaborative filtering and
content-based filtering.

Why blend these two specifically: they fail in opposite, complementary
ways. Item-CF needs co-rating history to work at all, so it is useless
for a brand-new movie nobody has rated yet, but its recommendations often
have genuine "people like you also loved this, for reasons genre tags
don't capture" quality. Content-based needs no co-rating history (genre
and tags are known the moment a movie is added), so it handles new-item
cold start gracefully, but it can only ever recommend things that
resemble what a user already watches — it will never surprise you with a
different genre. Blending them lets the content-based signal fill in
exactly where collaborative filtering goes quiet, and vice versa.

The blend:

    hybrid_score(u, i) = alpha * normalized_cf_score(u, i)
                        + (1 - alpha) * normalized_content_score(u, i)

alpha=1.0 is pure collaborative filtering, alpha=0.0 is pure
content-based. The two sub-algorithms score on incomparable scales
(item_cf predicts a 0.5-5 star rating; content-based produces a cosine
similarity, roughly -1 to 1) so each is independently min-max normalized
to [0, 1] across the current candidate pool *before* blending — otherwise
whichever sub-score happens to have the larger raw numbers would silently
dominate regardless of alpha.

alpha is a genuine experiment, not a guess: see
evaluation/sweep_hybrid_alpha.py, which retrains/evaluates this algorithm
across a range of alpha values and reports how Precision@K, Recall@K,
coverage, and diversity move as the blend shifts from all-CF to
all-content. There's no universally "correct" alpha — it's a real
precision/diversity tradeoff to report, not a bug to fix.
"""

from typing import List, Tuple

import numpy as np
import pandas as pd

from algorithms.base import BaseRecommender
from algorithms.item_cf import ItemCFRecommender
from algorithms.content_based import ContentBasedRecommender

DEFAULT_ALPHA = 0.5


def _min_max_normalize(scores: dict) -> dict:
    if not scores:
        return {}
    values = np.array(list(scores.values()), dtype=np.float64)
    lo, hi = values.min(), values.max()
    if hi - lo < 1e-12:
        return {k: 0.5 for k in scores}  # all-equal scores -> neutral, no fake signal
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


class HybridRecommender(BaseRecommender):
    name = "hybrid"
    display_name = "Hybrid (CF + Content-Based)"

    def __init__(self, alpha: float = DEFAULT_ALPHA):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.alpha = alpha
        self.cf = ItemCFRecommender()
        self.content = ContentBasedRecommender()
        self.n_movies = 0

    def fit(self, train_ratings: pd.DataFrame, movies: pd.DataFrame) -> None:
        self.cf.fit(train_ratings, movies)
        self.content.fit(train_ratings, movies)
        self.n_movies = len(movies)

    def recommend(self, user_id: int, n: int = 10,
                   exclude_seen: bool = True) -> List[Tuple[int, float]]:
        # Score the full unseen catalog from both sub-algorithms so
        # normalization (and therefore alpha) reflects the true score
        # distribution, not just an arbitrary top-K slice from each.
        pool_size = self.n_movies
        cf_scores = dict(self.cf.recommend(user_id, n=pool_size, exclude_seen=exclude_seen))
        content_scores = dict(self.content.recommend(user_id, n=pool_size, exclude_seen=exclude_seen))

        cf_norm = _min_max_normalize(cf_scores)
        content_norm = _min_max_normalize(content_scores)

        candidates = set(cf_norm) | set(content_norm)
        blended = {
            m: self.alpha * cf_norm.get(m, 0.0) + (1 - self.alpha) * content_norm.get(m, 0.0)
            for m in candidates
        }

        ranked = sorted(blended.items(), key=lambda pair: pair[1], reverse=True)
        return ranked[:n]

    def predict(self, user_id: int, movie_id: int):
        # Only the CF half of this hybrid predicts on the star-rating
        # scale; content-based has no rating-scale prediction to blend
        # in (see content_based.py), so RMSE/MAE for "hybrid" is really
        # just RMSE/MAE for its CF component.
        return self.cf.predict(user_id, movie_id)

    def similar_to_movie(self, movie_id: int, n: int = 10) -> List[Tuple[int, float]]:
        # Same normalize-then-blend idea as recommend(), just keyed by a
        # seed movie instead of a user. item_cf's neighbor list is capped
        # at top_k_neighbors (memory reasons, see item_cf.py) regardless
        # of what n is requested here — that's fine, the blend only needs
        # whatever candidates each sub-algorithm is willing to offer.
        cf_scores = dict(self.cf.similar_to_movie(movie_id, n=self.cf.top_k_neighbors))
        content_scores = dict(self.content.similar_to_movie(movie_id, n=self.n_movies))

        cf_norm = _min_max_normalize(cf_scores)
        content_norm = _min_max_normalize(content_scores)

        candidates = (set(cf_norm) | set(content_norm)) - {movie_id}
        blended = {
            m: self.alpha * cf_norm.get(m, 0.0) + (1 - self.alpha) * content_norm.get(m, 0.0)
            for m in candidates
        }

        ranked = sorted(blended.items(), key=lambda pair: pair[1], reverse=True)
        return ranked[:n]
