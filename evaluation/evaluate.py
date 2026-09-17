"""
The evaluation harness: takes any BaseRecommender, a train/test split, and
produces one results dict with every metric from metrics.py. This is what
makes the comparison page possible — it never looks at *how* an algorithm
works, only at its recommend()/predict() outputs, so it treats all eleven
algorithms identically.

Design choices worth knowing about when reading the numbers:

- RMSE/MAE only use test rows an algorithm's predict() actually answered
  (returned something other than None). An algorithm that only supports
  ranking (content-based, association rules, knowledge-based, ...) reports
  rmse/mae as null rather than a fabricated number.

- Precision@K/Recall@K/diversity/novelty are computed per test user, then
  averaged. A user is skipped entirely if they have zero "relevant" test
  items (rating >= RELEVANCE_THRESHOLD) — recall is undefined with no
  relevant items to find, and including such a user at precision/recall=0
  would penalize the algorithm for something that has nothing to do with
  its quality (see metrics.recall_at_k's docstring).

- "Relevant" means rating >= 4.0 out of 5, not "the user rated it at all."
  A user who rated a movie 1.5 stars did watch it, but recommending it
  again would be a bad recommendation, not a good one — treating every
  test rating as a hit would reward algorithms for correctly guessing
  movies the user disliked.

- Novelty and diversity are computed against the *training* data's
  popularity counts and a fixed genre feature space (metrics.py), not
  against each algorithm's own internal notion of similarity — otherwise
  content-based would grade its own diversity homework.
"""

import json
import os
from typing import Dict, Optional

import numpy as np
import pandas as pd

from algorithms.base import BaseRecommender
from evaluation import metrics

RELEVANCE_THRESHOLD = 4.0
DEFAULT_K = 10
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def _mean_or_none(values):
    return float(np.mean(values)) if values else None


def evaluate_algorithm(algo: BaseRecommender, train: pd.DataFrame, test: pd.DataFrame,
                        movies: pd.DataFrame, k: int = DEFAULT_K,
                        relevance_threshold: float = RELEVANCE_THRESHOLD) -> Dict:
    feature_matrix, movie_row = metrics.build_genre_feature_matrix(movies)
    item_popularity_count = train.groupby("movieId")["rating"].count().to_dict()
    n_ratings_total = len(train)

    # --- accuracy: RMSE / MAE (only over rows predict() actually answers) ---
    actuals, preds = [], []
    for row in test.itertuples(index=False):
        p = algo.predict(row.userId, row.movieId)
        if p is not None:
            actuals.append(row.rating)
            preds.append(p)
    rmse_val = metrics.rmse(actuals, preds) if preds else None
    mae_val = metrics.mae(actuals, preds) if preds else None

    # --- ranking quality: Precision@K / Recall@K / coverage / diversity / novelty ---
    precisions, recalls, diversities, novelties = [], [], [], []
    all_recommended = set()

    for user_id, group in test.groupby("userId"):
        relevant = set(group.loc[group["rating"] >= relevance_threshold, "movieId"])
        if not relevant:
            continue

        recs = algo.recommend(user_id, n=k, exclude_seen=True)
        rec_ids = [int(m) for m, _ in recs]
        if not rec_ids:
            continue

        precisions.append(metrics.precision_at_k(rec_ids, relevant, k))
        recalls.append(metrics.recall_at_k(rec_ids, relevant, k))
        all_recommended.update(rec_ids)
        novelties.append(metrics.novelty(rec_ids, item_popularity_count, n_ratings_total))
        if len(rec_ids) >= 2:
            diversities.append(metrics.intra_list_diversity(rec_ids, feature_matrix, movie_row))

    return {
        "algorithm": algo.name,
        "display_name": algo.display_name,
        "k": k,
        "relevance_threshold": relevance_threshold,
        "n_test_users_evaluated": len(precisions),
        "rmse": rmse_val,
        "mae": mae_val,
        "n_predictions_scored": len(preds),
        "precision_at_k": _mean_or_none(precisions),
        "recall_at_k": _mean_or_none(recalls),
        "coverage": metrics.catalog_coverage(all_recommended, len(movies)),
        "diversity": _mean_or_none(diversities),
        "novelty": _mean_or_none(novelties),
    }


def save_results(results: Dict, path: Optional[str] = None) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = path or os.path.join(RESULTS_DIR, f"{results['algorithm']}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    return path


def load_all_results() -> Dict[str, Dict]:
    """Reads every evaluation/results/*.json into {algorithm_name: results}
    — this is what the /compare API route and the comparison dashboard read."""
    if not os.path.isdir(RESULTS_DIR):
        return {}
    all_results = {}
    for filename in os.listdir(RESULTS_DIR):
        if filename.endswith(".json") and filename != "summary.json":
            with open(os.path.join(RESULTS_DIR, filename)) as f:
                data = json.load(f)
                all_results[data["algorithm"]] = data
    return all_results
