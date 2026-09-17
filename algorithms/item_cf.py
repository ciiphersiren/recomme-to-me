"""
Item-based collaborative filtering.

Idea: two movies are "similar" if the same users tend to rate them
similarly (not because of their content — Toy Story and Up are "similar"
here purely because Pixar fans rate both highly, regardless of genre tags).
Once we know movie similarities, we predict how much a user would like an
unseen movie by looking at how they rated *similar* movies they've already
seen.

Similarity metric: adjusted cosine similarity (Sarwar et al., 2001).
Plain cosine similarity between two movies' raw rating vectors is biased by
each user's personal rating scale — a generous user who rates everything
4-5 stars inflates similarity between any two movies they've both seen.
Adjusted cosine fixes this by mean-centering each rating around that
user's own average *before* computing similarity, so what matters is
whether a user rated movie A relatively higher or lower than their usual,
compared to movie B.

Two tradeoffs worth calling out (an interviewer will ask about both):

1. Rare items are pruned before similarity is computed (MIN_RATINGS_PER_ITEM).
   A movie rated by only one or two people produces a similarity score
   that is really just noise — there's no statistical basis for
   "similar" with a sample size of one. We still let rare movies be
   *recommended* (via the popularity fallback below), we just don't trust
   them to anchor similarity math.

2. Memory: a dense item-item similarity matrix is O(n_items^2). At ~9,700
   movies that's already ~90M cells; on ml-25m (60k+ movies) a dense
   matrix would blow past several GB. We keep the full matrix only
   transiently (float32) and immediately collapse it to a top-K neighbor
   list per item, which is what prediction actually needs. This is the
   first thing that would need to change (e.g. approximate nearest
   neighbors, or sparse-only similarity) if this project moved to a
   bigger dataset.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from algorithms.base import BaseRecommender

MIN_RATINGS_PER_ITEM = 3
TOP_K_NEIGHBORS = 30
RATING_MIN, RATING_MAX = 0.5, 5.0


class ItemCFRecommender(BaseRecommender):
    name = "item_cf"
    display_name = "Item-Based Collaborative Filtering"

    def __init__(self, min_ratings_per_item: int = MIN_RATINGS_PER_ITEM,
                 top_k_neighbors: int = TOP_K_NEIGHBORS):
        self.min_ratings_per_item = min_ratings_per_item
        self.top_k_neighbors = top_k_neighbors

        self.neighbors: Dict[int, List[Tuple[int, float]]] = {}
        self.item_mean: Dict[int, float] = {}
        self.global_mean: float = 0.0
        self.user_ratings: Dict[int, Dict[int, float]] = {}
        self.user_mean: Dict[int, float] = {}
        self.popularity_rank: List[int] = []  # fallback order, most-rated first

    def fit(self, train_ratings: pd.DataFrame, movies: pd.DataFrame) -> None:
        self.global_mean = float(train_ratings["rating"].mean())

        counts = train_ratings.groupby("movieId")["rating"].count()
        kept_items = counts[counts >= self.min_ratings_per_item].index
        filtered = train_ratings[train_ratings["movieId"].isin(kept_items)]

        matrix = filtered.pivot_table(index="userId", columns="movieId", values="rating")

        self.item_mean = matrix.mean(axis=0, skipna=True).to_dict()
        self.user_mean = matrix.mean(axis=1, skipna=True).to_dict()

        # Adjusted cosine: center each rated cell around that user's mean,
        # leave unrated cells at 0 (equivalent to "no signal", the standard
        # simplification for this technique).
        centered = matrix.sub(matrix.mean(axis=1), axis=0).fillna(0.0)
        item_ids = list(centered.columns)
        item_index = {m: i for i, m in enumerate(item_ids)}

        X = centered.to_numpy(dtype=np.float32).T  # items x users
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1e-8
        X_normed = X / norms

        similarity = X_normed @ X_normed.T  # items x items, float32
        np.fill_diagonal(similarity, -1.0)  # never recommend an item as its own neighbor

        # Collapse the dense matrix to a top-K neighbor list per item, then
        # let it be garbage-collected — this is the only reason we can
        # afford to build the dense matrix at all.
        k = min(self.top_k_neighbors, len(item_ids) - 1)
        top_k_idx = np.argpartition(-similarity, kth=k, axis=1)[:, :k]
        for row, movie_id in enumerate(item_ids):
            candidate_idx = top_k_idx[row]
            sims = similarity[row, candidate_idx]
            order = np.argsort(-sims)
            neighbors = [
                (item_ids[candidate_idx[i]], float(sims[i]))
                for i in order if sims[i] > 0
            ]
            self.neighbors[movie_id] = neighbors
        del similarity, X_normed, X

        self.user_ratings = (
            train_ratings.groupby("userId")
            .apply(lambda g: dict(zip(g["movieId"], g["rating"])), include_groups=False)
            .to_dict()
        )

        self.popularity_rank = list(
            train_ratings.groupby("movieId")["rating"].count().sort_values(ascending=False).index
        )

    def predict(self, user_id: int, movie_id: int) -> Optional[float]:
        neighbors = self.neighbors.get(movie_id)
        user_rated = self.user_ratings.get(user_id, {})

        if not neighbors or not user_rated:
            return self._fallback(user_id, movie_id)

        num, den = 0.0, 0.0
        for neighbor_id, sim in neighbors:
            r = user_rated.get(neighbor_id)
            if r is None:
                continue
            num += sim * r
            den += abs(sim)

        if den == 0:
            return self._fallback(user_id, movie_id)

        pred = num / den
        return float(np.clip(pred, RATING_MIN, RATING_MAX))

    def _fallback(self, user_id: int, movie_id: int) -> float:
        """No similar-item overlap for this user — fall back to the item's
        own average, then the user's average, then the global average."""
        if movie_id in self.item_mean and not np.isnan(self.item_mean[movie_id]):
            return float(self.item_mean[movie_id])
        if user_id in self.user_mean and not np.isnan(self.user_mean[user_id]):
            return float(self.user_mean[user_id])
        return float(self.global_mean)

    def recommend(self, user_id: int, n: int = 10,
                   exclude_seen: bool = True) -> List[Tuple[int, float]]:
        seen = set(self.user_ratings.get(user_id, {}).keys()) if exclude_seen else set()

        candidates = [m for m in self.neighbors.keys() if m not in seen]
        scored = [(m, self.predict(user_id, m)) for m in candidates]
        scored.sort(key=lambda pair: pair[1], reverse=True)

        results = scored[:n]
        if len(results) < n:
            already = {m for m, _ in results} | seen
            for m in self.popularity_rank:
                if m not in already:
                    results.append((m, self.item_mean.get(m, self.global_mean)))
                    already.add(m)
                if len(results) == n:
                    break
        return results

    def similar_to_movie(self, movie_id: int, n: int = 10) -> List[Tuple[int, float]]:
        """
        This is the one algorithm where "similar movies" isn't a separate
        computation bolted on afterward — `self.neighbors[movie_id]` *is*
        the adjusted-cosine similarity list built in fit(), already sorted
        and already excluding the movie itself. If the seed movie was
        pruned for having too few ratings (MIN_RATINGS_PER_ITEM), there's
        no reliable co-rating signal for it at all, so we fall back to
        plain catalog popularity rather than a fabricated similarity.
        """
        neighbors = self.neighbors.get(movie_id)
        if neighbors:
            return neighbors[:n]
        return [
            (m, self.item_mean.get(m, self.global_mean))
            for m in self.popularity_rank if m != movie_id
        ][:n]
