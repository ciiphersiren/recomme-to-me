"""
Trains every Tier 1 algorithm on the shared train/test split, evaluates
each one, writes results to evaluation/results/<name>.json, and pickles
each fitted model to data/processed/models/<name>.pkl so the Flask API
can load them instantly instead of retraining (matrix factorization alone
takes ~15-20s) on every restart.

Run this whenever the dataset changes or an algorithm's code changes:

    python train_models.py
"""

import os
import pickle
import time

from data.loader import load_ratings, load_movies, train_test_split
from evaluation.evaluate import evaluate_algorithm, save_results

from algorithms.popularity import PopularityRecommender
from algorithms.item_cf import ItemCFRecommender
from algorithms.content_based import ContentBasedRecommender
from algorithms.matrix_factorization import MatrixFactorizationRecommender
from algorithms.hybrid import HybridRecommender

MODELS_DIR = os.path.join(os.path.dirname(__file__), "data", "processed", "models")

ALGORITHMS = [
    PopularityRecommender,
    ItemCFRecommender,
    ContentBasedRecommender,
    MatrixFactorizationRecommender,
    HybridRecommender,
]


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Loading data...")
    ratings = load_ratings()
    movies = load_movies()
    train, test = train_test_split(ratings)
    print(f"  {len(train):,} train rows, {len(test):,} test rows, "
          f"{ratings['userId'].nunique()} users, {len(movies):,} movies\n")

    summary_rows = []

    for cls in ALGORITHMS:
        algo = cls()
        print(f"[{algo.name}] fitting...")
        t0 = time.time()
        algo.fit(train, movies)
        fit_time = time.time() - t0
        print(f"[{algo.name}] fit in {fit_time:.1f}s, evaluating...")

        t0 = time.time()
        results = evaluate_algorithm(algo, train, test, movies)
        eval_time = time.time() - t0
        results["fit_time_seconds"] = round(fit_time, 2)
        save_results(results)

        model_path = os.path.join(MODELS_DIR, f"{algo.name}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(algo, f)

        print(f"[{algo.name}] evaluated in {eval_time:.1f}s -> {model_path}")
        print(f"  RMSE={results['rmse']}, MAE={results['mae']}, "
              f"Precision@10={results['precision_at_k']}, Recall@10={results['recall_at_k']}, "
              f"Coverage={results['coverage']:.3f}, Diversity={results['diversity']}\n")
        summary_rows.append(results)

    print("\n=== Summary ===")
    header = f"{'algorithm':<20}{'RMSE':>8}{'MAE':>8}{'P@10':>8}{'R@10':>8}{'Coverage':>10}{'Diversity':>11}"
    print(header)
    for r in summary_rows:
        def fmt(x):
            return f"{x:.3f}" if isinstance(x, (int, float)) else "  n/a"
        print(f"{r['algorithm']:<20}{fmt(r['rmse']):>8}{fmt(r['mae']):>8}"
              f"{fmt(r['precision_at_k']):>8}{fmt(r['recall_at_k']):>8}"
              f"{fmt(r['coverage']):>10}{fmt(r['diversity']):>11}")


if __name__ == "__main__":
    main()
