"""
Matrix factorization via hand-rolled SGD (a from-scratch mini version of
the model that won the Netflix Prize).

The idea: assume every user and every movie can be described by a short
vector of k "latent factors" — nobody labels what factor #7 means, but the
model might discover it correlates with "quiet character-driven drama" or
"needs subtitles to enjoy." A user's predicted rating for a movie is:

    r_hat(u, i) = mu + b_u + b_i + p_u . q_i

    mu   = global average rating (the sane "know-nothing" starting point)
    b_u  = this user's bias (do they rate everything half a star higher
           than average, regardless of movie?)
    b_i  = this movie's bias (is it just broadly beloved/hated?)
    p_u  = this user's latent taste vector (length k)
    q_i  = this movie's latent factor vector (length k)
    p_u . q_i = dot product — how well this user's taste lines up with
                what this movie offers

We never observe mu, b_u, b_i, p_u, q_i directly — we *learn* them by
gradient descent: for every known (user, movie, rating) in the training
set, compute the error e = rating - r_hat, then nudge every parameter a
small step in the direction that would have reduced that error, repeated
over many passes (epochs) over the data. This is Stochastic Gradient
Descent because we update after each individual rating, not the whole
dataset at once (that would be batch gradient descent).

The update rule for each observed (u, i, r), with learning rate lr and
L2 regularization strength reg:

    e = r - r_hat(u, i)
    b_u <- b_u + lr * (e - reg * b_u)
    b_i <- b_i + lr * (e - reg * b_i)
    p_u <- p_u + lr * (e * q_i - reg * p_u)
    q_i <- q_i + lr * (e * p_u - reg * q_i)

The `- reg * x` term in every update is what keeps factors from growing
without bound to memorize noise in the training data (classic
overfitting) — it's a constant pull back toward zero, fighting the pull
toward fitting the observed rating exactly.

A real, easy-to-hit failure mode: if the learning rate is too high, the
updates overshoot, the error grows instead of shrinking, and the
parameters explode to NaN/inf within a handful of epochs. `fit()` tracks
training RMSE per epoch specifically so this is visible (RMSE should fall
smoothly epoch over epoch; if it climbs or turns to NaN, the learning
rate is too high for this regularization strength, or vice versa) rather
than failing silently.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from algorithms.base import BaseRecommender

RATING_MIN, RATING_MAX = 0.5, 5.0


class MatrixFactorizationRecommender(BaseRecommender):
    name = "matrix_factorization"
    display_name = "Matrix Factorization (SGD)"

    def __init__(self, n_factors: int = 20, learning_rate: float = 0.006,
                 regularization: float = 0.02, n_epochs: int = 25,
                 random_state: int = 42, verbose: bool = False):
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.n_epochs = n_epochs
        self.random_state = random_state
        self.verbose = verbose

        self.user_to_idx: Dict[int, int] = {}
        self.item_to_idx: Dict[int, int] = {}
        self.idx_to_item: List[int] = []
        self.mu: float = 0.0
        self.b_u: Optional[np.ndarray] = None
        self.b_i: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None  # users x k
        self.Q: Optional[np.ndarray] = None  # items x k
        self.train_rmse_history: List[float] = []
        self.user_seen: Dict[int, set] = {}

    def fit(self, train_ratings: pd.DataFrame, movies: pd.DataFrame) -> None:
        rng = np.random.default_rng(self.random_state)

        user_ids = train_ratings["userId"].unique()
        item_ids = train_ratings["movieId"].unique()
        self.user_to_idx = {u: i for i, u in enumerate(user_ids)}
        self.item_to_idx = {m: i for i, m in enumerate(item_ids)}
        self.idx_to_item = list(item_ids)

        n_users, n_items = len(user_ids), len(item_ids)
        self.mu = float(train_ratings["rating"].mean())
        self.b_u = np.zeros(n_users)
        self.b_i = np.zeros(n_items)
        # small random init — zeros for P/Q would make every user/item
        # factor identical forever, since the gradient update is symmetric
        self.P = rng.normal(0, 0.1, (n_users, self.n_factors))
        self.Q = rng.normal(0, 0.1, (n_items, self.n_factors))

        u_idx = train_ratings["userId"].map(self.user_to_idx).to_numpy()
        i_idx = train_ratings["movieId"].map(self.item_to_idx).to_numpy()
        r_vals = train_ratings["rating"].to_numpy()
        n_samples = len(r_vals)

        lr, reg = self.learning_rate, self.regularization
        order = np.arange(n_samples)

        for epoch in range(self.n_epochs):
            rng.shuffle(order)
            squared_error_sum = 0.0

            for idx in order:
                u, i, r = u_idx[idx], i_idx[idx], r_vals[idx]
                pred = self.mu + self.b_u[u] + self.b_i[i] + self.P[u] @ self.Q[i]
                e = r - pred

                self.b_u[u] += lr * (e - reg * self.b_u[u])
                self.b_i[i] += lr * (e - reg * self.b_i[i])
                p_u_old = self.P[u].copy()
                self.P[u] += lr * (e * self.Q[i] - reg * self.P[u])
                self.Q[i] += lr * (e * p_u_old - reg * self.Q[i])

                squared_error_sum += e * e

            rmse = float(np.sqrt(squared_error_sum / n_samples))
            self.train_rmse_history.append(rmse)

            if not np.isfinite(rmse):
                raise ValueError(
                    f"Training diverged at epoch {epoch + 1} (RMSE became non-finite). "
                    f"learning_rate={lr} is very likely too high for "
                    f"regularization={reg} — try halving the learning rate."
                )
            if self.verbose:
                print(f"epoch {epoch + 1}/{self.n_epochs}  train RMSE={rmse:.4f}")

        self.user_seen = train_ratings.groupby("userId")["movieId"].apply(set).to_dict()

    def predict(self, user_id: int, movie_id: int) -> Optional[float]:
        u = self.user_to_idx.get(user_id)
        i = self.item_to_idx.get(movie_id)

        # Cold start: brand-new user and/or movie with zero training
        # ratings has no learned bias or factor vector at all. There is no
        # "correct" answer here (this is the fundamental cold-start
        # problem, not a bug) — we fall back to whatever signal exists:
        # item bias alone, user bias alone, or the global mean.
        if u is None and i is None:
            pred = self.mu
        elif i is None:
            pred = self.mu + self.b_u[u]
        elif u is None:
            pred = self.mu + self.b_i[i]
        else:
            pred = self.mu + self.b_u[u] + self.b_i[i] + self.P[u] @ self.Q[i]

        return float(np.clip(pred, RATING_MIN, RATING_MAX))

    def recommend(self, user_id: int, n: int = 10,
                   exclude_seen: bool = True) -> List[Tuple[int, float]]:
        u = self.user_to_idx.get(user_id)
        seen = self.user_seen.get(user_id, set()) if exclude_seen else set()

        if u is None:
            # No training history for this user at all — every item
            # collapses to mu + b_i, i.e. this degrades gracefully into
            # the popularity baseline (unweighted item bias order).
            scores = self.mu + self.b_i
        else:
            scores = self.mu + self.b_u[u] + self.b_i + self.Q @ self.P[u]

        order = np.argsort(-scores)
        results = []
        for idx in order:
            movie_id = self.idx_to_item[idx]
            if movie_id in seen:
                continue
            results.append((movie_id, float(np.clip(scores[idx], RATING_MIN, RATING_MAX))))
            if len(results) == n:
                break
        return results

    def similar_to_movie(self, movie_id: int, n: int = 10) -> List[Tuple[int, float]]:
        """
        Neither ratings nor genres — this is "similar" purely in terms of
        the k hidden taste factors gradient descent discovered on its own.
        Two movies end up close in this space if the *same kinds of
        users* tended to rate them similarly, even if a human wouldn't
        describe them as alike at all. Cosine similarity between the
        seed movie's learned vector q_i and every other q_j is the
        matrix-factorization-native way to ask "what's like this?" —
        distinct from item_cf's raw co-rating similarity because it's
        similarity in a *compressed, denoised* representation rather than
        the raw rating matrix.
        """
        idx = self.item_to_idx.get(movie_id)
        if idx is None:
            return []

        seed = self.Q[idx]
        seed_norm = np.linalg.norm(seed)
        if seed_norm == 0:
            return []

        norms = np.linalg.norm(self.Q, axis=1)
        norms[norms == 0] = 1e-8
        sims = (self.Q @ seed) / (norms * seed_norm)

        order = np.argsort(-sims)
        results = []
        for i in order:
            if i == idx:
                continue
            results.append((self.idx_to_item[i], float(sims[i])))
            if len(results) == n:
                break
        return results
