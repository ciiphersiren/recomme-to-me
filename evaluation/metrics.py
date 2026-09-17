"""
Shared metrics every algorithm is scored with. Kept as plain functions
(no classes, no state) so they're trivial to unit-test and to explain one
at a time — each function takes plain lists/arrays in, plain numbers out.

Two families of metric, because "good recommendations" isn't one number:

Accuracy metrics (RMSE, MAE) ask "if we predict a star rating, how close
is it to what the user actually gave?" Only meaningful for algorithms that
implement predict() (see algorithms/base.py) — a pure ranking algorithm
like popularity or content-based has nothing to compare against a real
rating.

Ranking/business metrics (Precision@K, Recall@K, coverage, diversity,
novelty) ask "if we hand the user a top-K list, is it any good?" These
apply to every algorithm, because every algorithm implements recommend().
Note Precision@K and Recall@K alone don't tell the whole story: an
algorithm that only ever recommends the same 10 blockbusters could score
well on both while being useless as a *recommender* — that's what
coverage and diversity are for.
"""

import math
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np


def rmse(actuals: Sequence[float], predictions: Sequence[float]) -> float:
    actuals = np.asarray(actuals, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    return float(np.sqrt(np.mean((actuals - predictions) ** 2)))


def mae(actuals: Sequence[float], predictions: Sequence[float]) -> float:
    actuals = np.asarray(actuals, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    return float(np.mean(np.abs(actuals - predictions)))


def precision_at_k(recommended_ids: Sequence[int], relevant_ids: Set[int], k: int) -> float:
    """Of the top-k items we recommended, what fraction were actually
    relevant (the user rated them >= the "liked it" threshold in the held-out
    test data)? Divides by k (not by however many we actually returned),
    so an algorithm that can't fill all k slots is penalized, not rewarded."""
    top_k = recommended_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for m in top_k if m in relevant_ids)
    return hits / k


def recall_at_k(recommended_ids: Sequence[int], relevant_ids: Set[int], k: int) -> float:
    """Of everything the user actually liked in the test set, what
    fraction did our top-k list surface? Undefined (not 0) when a user has
    zero relevant test items — callers should skip such users rather than
    counting them as a recall of 0, which would understate performance for
    reasons that have nothing to do with the algorithm."""
    if not relevant_ids:
        raise ValueError("recall_at_k called with no relevant items — caller should skip this user")
    top_k = recommended_ids[:k]
    hits = sum(1 for m in top_k if m in relevant_ids)
    return hits / len(relevant_ids)


def catalog_coverage(all_recommended_ids: Set[int], catalog_size: int) -> float:
    """What fraction of the entire catalog did this algorithm ever
    recommend to *anyone* during evaluation? Low coverage is the
    fingerprint of an algorithm stuck recommending the same popular
    handful of items to every user — a real failure mode for popularity
    and, less obviously, for collaborative filtering on sparse data."""
    if catalog_size == 0:
        return 0.0
    return len(all_recommended_ids) / catalog_size


def build_genre_feature_matrix(movies) -> Tuple[np.ndarray, Dict[int, int]]:
    """
    One-hot genre matrix (movies x genres), used only as a fixed,
    algorithm-independent yardstick for diversity — deliberately *not*
    each algorithm's own internal representation. If we measured
    content-based's diversity using its own TF-IDF vectors, a content-based
    list would look artificially diverse or artificially narrow depending
    on quirks of the vectorizer, rather than reflecting genuine genre
    spread. Every algorithm is judged by the same yardstick instead.
    """
    all_genres = sorted({g for genre_list in movies["genre_list"] for g in genre_list})
    genre_index = {g: i for i, g in enumerate(all_genres)}
    movie_ids = list(movies["movieId"])
    movie_row = {m: i for i, m in enumerate(movie_ids)}

    matrix = np.zeros((len(movie_ids), len(all_genres)), dtype=np.float32)
    for row, genre_list in zip(movies["movieId"], movies["genre_list"]):
        r = movie_row[row]
        for g in genre_list:
            matrix[r, genre_index[g]] = 1.0

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = matrix / norms
    return matrix, movie_row


def intra_list_diversity(recommended_ids: Sequence[int], feature_matrix: np.ndarray,
                          movie_row: Dict[int, int]) -> float:
    """Average pairwise dissimilarity (1 - cosine similarity) between every
    pair of items in one user's recommendation list. 0 = every
    recommendation is genre-identical, 1 = maximally spread across
    genres. Undefined for a list of 0 or 1 items (nothing to pair) —
    callers should skip those rather than defaulting to 0 or 1, either of
    which would misrepresent a list that's simply too short to judge."""
    rows = [movie_row[m] for m in recommended_ids if m in movie_row]
    if len(rows) < 2:
        raise ValueError("intra_list_diversity needs at least 2 known items")

    vectors = feature_matrix[rows]
    sim_matrix = vectors @ vectors.T
    n = len(rows)
    upper_triangle = sim_matrix[np.triu_indices(n, k=1)]
    return float(1.0 - upper_triangle.mean())


def novelty(recommended_ids: Sequence[int], item_popularity_count: Dict[int, int],
            n_ratings_total: int) -> float:
    """Self-information novelty: -log2(P(item)), averaged over the list.
    A movie every second person has rated carries almost no "surprise" —
    the user has probably already heard of it. An obscure movie rated by
    a handful of people carries a lot. This rewards algorithms for
    recommending things the user might not have found on their own,
    which pure accuracy metrics don't capture at all (in fact they often
    push in the opposite direction, toward safe, popular picks)."""
    if not recommended_ids or n_ratings_total == 0:
        return 0.0
    scores = []
    for m in recommended_ids:
        count = item_popularity_count.get(m, 0)
        p = max(count, 1) / n_ratings_total  # unseen-in-train items treated as maximally novel
        scores.append(-math.log2(p))
    return float(np.mean(scores))
