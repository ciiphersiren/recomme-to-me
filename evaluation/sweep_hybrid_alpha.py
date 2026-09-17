"""
The hybrid algorithm's blend weight (alpha) isn't a value we guessed —
this script is how we'd actually justify picking one. It fits the two
sub-models (item_cf, content_based) exactly once, then re-evaluates the
same HybridRecommender across a range of alpha values by just swapping
`self.alpha` between runs — no need to refit anything, since alpha only
affects how the two already-fitted sub-scores get combined at
recommend() time.

Run: python -m evaluation.sweep_hybrid_alpha
"""

import os

from data.loader import load_ratings, load_movies, train_test_split
from algorithms.hybrid import HybridRecommender
from evaluation.evaluate import evaluate_algorithm

ALPHAS = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "results", "hybrid_alpha_sweep.csv")


def main():
    ratings = load_ratings()
    movies = load_movies()
    train, test = train_test_split(ratings)

    hybrid = HybridRecommender(alpha=0.5)
    print("Fitting item_cf + content_based once (shared across every alpha)...")
    hybrid.fit(train, movies)

    rows = []
    for alpha in ALPHAS:
        hybrid.alpha = alpha
        results = evaluate_algorithm(hybrid, train, test, movies)
        results["alpha"] = alpha
        rows.append(results)
        print(f"alpha={alpha:<5} RMSE={results['rmse']:.4f}  "
              f"P@10={results['precision_at_k']:.4f}  R@10={results['recall_at_k']:.4f}  "
              f"Coverage={results['coverage']:.4f}  Diversity={results['diversity']:.4f}")

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        f.write("alpha,rmse,mae,precision_at_10,recall_at_10,coverage,diversity,novelty\n")
        for r in rows:
            f.write(f"{r['alpha']},{r['rmse']},{r['mae']},{r['precision_at_k']},"
                     f"{r['recall_at_k']},{r['coverage']},{r['diversity']},{r['novelty']}\n")
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
