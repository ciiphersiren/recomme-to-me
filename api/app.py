"""
Flask API. Two families of route, matching the two questions the
algorithms answer (see algorithms/base.py):

  - /api/movies/search, /api/similar/<algo>/<movie_id>, /api/similar-all/<movie_id>
    back the main app — "what's like this movie?" — no user required.
  - /api/users, /api/users/<id>/profile, /api/recommend/<algo>/<user_id>,
    /api/compare/<user_id> back Research Mode — "what should this real
    MovieLens person watch next?"

/api/evaluation serves the saved accuracy/ranking numbers for the
Comparison Dashboard's charts, computed against Research Mode's users.

Models are trained offline by train_models.py (matrix factorization alone
takes ~20s of gradient descent — nobody should wait for that on every
page load) and loaded once from data/processed/models/*.pkl at startup.
Run train_models.py at least once before starting this server.

No poster images: MovieLens ships titles/genres/years, not artwork, and
fetching real posters would mean an external API key and a network
dependency this project doesn't need. The frontend generates a
scrapbook-style placeholder "poster" per movie (a card colored/iconed by
its first genre) instead of hot-linking a third-party image API.
"""

import os
import pickle
import sys

# lets this run as `python api/app.py` from the project root without
# needing to be installed as a package or launched with `python -m`
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, jsonify, request
from flask_cors import CORS

import pandas as pd

from data.loader import load_ratings, load_movies, train_test_split
from evaluation.evaluate import load_all_results

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "models")
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

ALGO_ORDER = ["popularity", "item_cf", "content_based", "matrix_factorization", "hybrid"]

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
app.json.sort_keys = False  # keep ALGO_ORDER intact — Flask alphabetizes JSON keys by default
# this is a local dev server, not a CDN-fronted production site — always
# revalidate static files (css/js/html) instead of letting the browser
# cache them, so an edit here shows up on the next reload, not "eventually"
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
CORS(app)

print("Loading data...")
_ratings = load_ratings()
_movies = load_movies()
_train, _test = train_test_split(_ratings)

_movie_lookup = {
    int(row.movieId): {
        "movieId": int(row.movieId),
        "title": row.title,
        "genres": row.genre_list,
        "year": None if pd.isna(row.year) else int(row.year),
    }
    for row in _movies.itertuples(index=False)
}

# used only to rank movie-search results so well-known titles surface
# first (a search for "star" shouldn't bury Star Wars under obscure hits)
_movie_rating_counts = _ratings.groupby("movieId")["rating"].count().to_dict()
_movies_by_popularity = sorted(
    _movie_lookup.values(), key=lambda m: _movie_rating_counts.get(m["movieId"], 0), reverse=True
)

_models = {}
for name in ALGO_ORDER:
    path = os.path.join(MODELS_DIR, f"{name}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            _models[name] = pickle.load(f)
        print(f"  loaded model: {name}")
    else:
        print(f"  WARNING: no trained model found for '{name}' at {path} "
              f"— run `python train_models.py` first")


def _movie_info(movie_id: int):
    return _movie_lookup.get(int(movie_id), {
        "movieId": int(movie_id), "title": f"Unknown movie #{movie_id}",
        "genres": [], "year": None,
    })


def _enrich(recommendations):
    return [
        {**_movie_info(movie_id), "score": round(float(score), 4)}
        for movie_id, score in recommendations
    ]


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/api/algorithms")
def api_algorithms():
    return jsonify([
        {"name": name, "display_name": _models[name].display_name}
        for name in ALGO_ORDER if name in _models
    ])


@app.route("/api/users")
def api_users():
    counts = _ratings.groupby("userId")["rating"].count()
    users = [
        {"userId": int(uid), "rating_count": int(count)}
        for uid, count in counts.sort_values(ascending=False).items()
    ]
    return jsonify(users)


@app.route("/api/users/<int:user_id>/profile")
def api_user_profile(user_id):
    user_ratings = _ratings[_ratings["userId"] == user_id].sort_values("timestamp", ascending=False)

    if user_ratings.empty:
        return jsonify({
            "userId": user_id, "exists": False, "rating_count": 0,
            "history": [], "top_genres": [],
        })

    history = [
        {**_movie_info(row.movieId), "rating": float(row.rating),
         "timestamp": row.timestamp.isoformat()}
        for row in user_ratings.itertuples(index=False)
    ]

    genre_weight = {}
    for row in user_ratings.itertuples(index=False):
        info = _movie_info(row.movieId)
        for g in info["genres"]:
            genre_weight[g] = genre_weight.get(g, 0.0) + float(row.rating)
    top_genres = sorted(genre_weight.items(), key=lambda p: p[1], reverse=True)[:5]

    return jsonify({
        "userId": user_id,
        "exists": True,
        "rating_count": len(user_ratings),
        "history": history,
        "top_genres": [{"genre": g, "weight": round(w, 1)} for g, w in top_genres],
    })


@app.route("/api/recommend/<algo_name>/<int:user_id>")
def api_recommend(algo_name, user_id):
    if algo_name not in _models:
        return jsonify({"error": f"unknown or untrained algorithm '{algo_name}'"}), 404

    n = request.args.get("n", default=10, type=int)
    model = _models[algo_name]
    recs = model.recommend(user_id, n=n, exclude_seen=True)

    return jsonify({
        "algorithm": algo_name,
        "display_name": model.display_name,
        "userId": user_id,
        "recommendations": _enrich(recs),
    })


@app.route("/api/movies/search")
def api_movie_search():
    """Powers the seed-movie search box — this is the app's main entry
    point now (type a movie, see what every algorithm thinks is similar),
    so results are ranked by how many people rated the movie in the
    training data, not alphabetically, to surface recognizable titles."""
    query = request.args.get("q", default="", type=str).strip().lower()
    limit = request.args.get("limit", default=8, type=int)
    if not query:
        return jsonify([])

    matches = [m for m in _movies_by_popularity if query in m["title"].lower()]
    return jsonify(matches[:limit])


@app.route("/api/movies/popular")
def api_movies_popular():
    """Feeds the homepage's quick-pick chips ('or try one of these') so
    someone with no movie in mind yet still has a one-click way in."""
    limit = request.args.get("limit", default=6, type=int)
    return jsonify(_movies_by_popularity[:limit])


@app.route("/api/movies/<int:movie_id>")
def api_movie_detail(movie_id):
    if movie_id not in _movie_lookup:
        return jsonify({"error": f"unknown movieId {movie_id}"}), 404
    return jsonify(_movie_lookup[movie_id])


@app.route("/api/similar/<algo_name>/<int:movie_id>")
def api_similar(algo_name, movie_id):
    if algo_name not in _models:
        return jsonify({"error": f"unknown or untrained algorithm '{algo_name}'"}), 404

    n = request.args.get("n", default=10, type=int)
    model = _models[algo_name]
    sims = model.similar_to_movie(movie_id, n=n)

    return jsonify({
        "algorithm": algo_name,
        "display_name": model.display_name,
        "seedMovieId": movie_id,
        "recommendations": _enrich(sims),
    })


@app.route("/api/similar-all/<int:movie_id>")
def api_similar_all(movie_id):
    """The main comparison view: one seed movie, every algorithm's own
    'more like this' answer, side by side. Counterpart to /api/compare,
    which does the same thing but seeded by an existing viewer instead —
    that one now backs the secondary research-mode page."""
    n = request.args.get("n", default=10, type=int)
    results = {}
    for name in ALGO_ORDER:
        if name not in _models:
            continue
        model = _models[name]
        sims = model.similar_to_movie(movie_id, n=n)
        results[name] = {
            "display_name": model.display_name,
            "recommendations": _enrich(sims),
        }
    return jsonify({
        "seedMovie": _movie_info(movie_id),
        "algorithms": results,
    })


@app.route("/api/for-you")
def api_for_you():
    """
    Powers the profile page's "recommended for you" shelves, built from
    someone's local, no-account "viewed" list (see frontend/js/common.js)
    instead of a MovieLens user_id. There's no per-user model to call
    recommend() on for a browser-only guest, so instead this reuses
    similar_to_movie() — already built for a single seed movie — across
    *every* movie in the viewed list, and merges the results: for each
    algorithm, call similar_to_movie() once per viewed movie, then average
    each candidate's score across however many of those calls it showed up
    in (not sum — summing would just reward a candidate for appearing
    often, regardless of how strongly any single call ranked it).
    Candidates already in the viewed list are excluded, same as
    exclude_seen does for a real user.

    This is a deliberately lightweight v1: it reuses each algorithm's
    single-movie similarity exactly as-is rather than adding a proper
    multi-item profile method to every algorithm (the way
    content_based.recommend() builds one from real ratings). Good enough
    to make "mark a few movies as seen" feel like it's actually
    personalizing something; a dedicated multi-seed profile per algorithm
    would be the next step if this needs to get more accurate.
    """
    raw_ids = request.args.get("movie_ids", default="", type=str)
    n = request.args.get("n", default=10, type=int)
    try:
        seed_ids = [int(x) for x in raw_ids.split(",") if x.strip()]
    except ValueError:
        return jsonify({"error": "movie_ids must be a comma-separated list of integers"}), 400

    if not seed_ids:
        return jsonify({"seedMovieIds": [], "algorithms": {}})

    seed_id_set = set(seed_ids)
    results = {}
    for name in ALGO_ORDER:
        if name not in _models:
            continue
        model = _models[name]

        score_sum, appearances = {}, {}
        for seed_id in seed_ids:
            for movie_id, score in model.similar_to_movie(seed_id, n=50):
                if movie_id in seed_id_set:
                    continue
                score_sum[movie_id] = score_sum.get(movie_id, 0.0) + score
                appearances[movie_id] = appearances.get(movie_id, 0) + 1

        averaged = [(m, score_sum[m] / appearances[m]) for m in score_sum]
        averaged.sort(key=lambda pair: pair[1], reverse=True)

        results[name] = {
            "display_name": model.display_name,
            "recommendations": _enrich(averaged[:n]),
        }

    return jsonify({"seedMovieIds": seed_ids, "algorithms": results})


@app.route("/api/compare/<int:user_id>")
def api_compare(user_id):
    n = request.args.get("n", default=10, type=int)
    results = {}
    for name in ALGO_ORDER:
        if name not in _models:
            continue
        model = _models[name]
        recs = model.recommend(user_id, n=n, exclude_seen=True)
        results[name] = {
            "display_name": model.display_name,
            "recommendations": _enrich(recs),
        }
    return jsonify({"userId": user_id, "algorithms": results})


@app.route("/api/evaluation")
def api_evaluation():
    all_results = load_all_results()
    ordered = [all_results[name] for name in ALGO_ORDER if name in all_results]
    return jsonify(ordered)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
