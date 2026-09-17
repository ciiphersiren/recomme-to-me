"""
Popularity baseline.

The simplest possible recommender: recommend whatever is broadly loved,
ignoring the target user's taste entirely. Every other algorithm in this
project is expected to beat it on Precision@K/Recall@K for a *specific*
user — if one can't, it isn't earning its complexity. It also doubles as
the cold-start fallback for algorithms (hybrid, demographic, graph-based)
that have nothing to go on for a brand-new user.

The one wrinkle: "highest average rating" alone is a trap. A movie with a
single 5-star rating would outrank The Shawshank Redemption's thousands of
ratings. We fix that with a Bayesian weighted rating (the same formula
IMDB's Top 250 uses):

    WR = (v / (v + m)) * R + (m / (v + m)) * C

    v = number of ratings the movie has
    R = the movie's own mean rating
    m = minimum number of ratings needed to be "trustworthy" (we use the
        75th percentile of rating counts across all movies)
    C = mean rating across the entire catalog

A movie with few ratings gets pulled toward the catalog-wide average C;
a movie with many ratings is trusted to speak for itself.
"""

from typing import List, Optional, Tuple

from algorithms.base import BaseRecommender


class PopularityRecommender(BaseRecommender):
    name = "popularity"
    display_name = "Popularity Baseline"

    def __init__(self, min_votes_percentile: float = 0.75):
        self.min_votes_percentile = min_votes_percentile
        self.movie_stats = None   # DataFrame: movieId -> count, mean, weighted_rating
        self.global_mean = None
        self.ranked_movie_ids = None
        self.user_seen = {}       # userId -> set of movieIds seen in training
        self.movie_genres = {}    # movieId -> genre_list, used only by similar_to_movie

    def fit(self, train_ratings, movies) -> None:
        stats = train_ratings.groupby("movieId")["rating"].agg(["count", "mean"])
        self.global_mean = train_ratings["rating"].mean()
        m = stats["count"].quantile(self.min_votes_percentile)
        v = stats["count"]
        r = stats["mean"]
        stats["weighted_rating"] = (v / (v + m)) * r + (m / (v + m)) * self.global_mean
        self.movie_stats = stats.sort_values("weighted_rating", ascending=False)
        self.ranked_movie_ids = list(self.movie_stats.index)

        self.user_seen = (
            train_ratings.groupby("userId")["movieId"].apply(set).to_dict()
        )
        self.movie_genres = dict(zip(movies["movieId"], movies["genre_list"]))

    def recommend(self, user_id: int, n: int = 10,
                   exclude_seen: bool = True) -> List[Tuple[int, float]]:
        seen = self.user_seen.get(user_id, set()) if exclude_seen else set()
        results = []
        for movie_id in self.ranked_movie_ids:
            if movie_id in seen:
                continue
            results.append((movie_id, float(self.movie_stats.loc[movie_id, "weighted_rating"])))
            if len(results) == n:
                break
        return results

    def predict(self, user_id: int, movie_id: int) -> Optional[float]:
        if self.movie_stats is not None and movie_id in self.movie_stats.index:
            return float(self.movie_stats.loc[movie_id, "weighted_rating"])
        return float(self.global_mean) if self.global_mean is not None else None

    def similar_to_movie(self, movie_id: int, n: int = 10) -> List[Tuple[int, float]]:
        """
        Popularity has no real notion of "similar" — it knows nothing
        about any movie's content or co-rating patterns. Its honest
        answer to "more like this" is: the most broadly loved movies that
        at least share a genre with the seed, falling back to overall
        popularity if too few genre-matching movies exist. This is
        deliberately the weakest of the five "more like this" answers —
        that gap is the point of comparing it against the others.
        """
        seed_genres = set(self.movie_genres.get(movie_id, []))
        genre_matches = [
            m for m in self.ranked_movie_ids
            if m != movie_id and seed_genres & set(self.movie_genres.get(m, []))
        ]
        pool = genre_matches if len(genre_matches) >= n else self.ranked_movie_ids

        results = []
        for m in pool:
            if m == movie_id:
                continue
            results.append((m, float(self.movie_stats.loc[m, "weighted_rating"])))
            if len(results) == n:
                break
        return results
