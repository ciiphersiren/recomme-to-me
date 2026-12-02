"""
Exploratory analysis of MovieLens ml-latest-small.

Prints the numbers behind the data-handling decisions in loader.py and
the algorithms: how ratings are spread, how sparse the user-movie matrix
is, how lopsided movie popularity is, and what the genre/tag vocabulary
looks like before TF-IDF sees it.

Run from the project root:
    python -m data.eda
"""

import pandas as pd

from data.loader import load_movies, load_ratings, load_tags
from algorithms.item_cf import MIN_RATINGS_PER_ITEM
from data.loader import MIN_RATINGS_TO_SPLIT


def section(title: str):
    print(f"\n== {title} " + "=" * max(0, 60 - len(title)))


def bar(fraction: float, width: int = 40) -> str:
    return "#" * round(fraction * width)


def rating_distribution(ratings: pd.DataFrame):
    section("Rating distribution")
    counts = ratings["rating"].value_counts().sort_index()
    total = counts.sum()
    peak = counts.max()
    for value, n in counts.items():
        print(f"  {value:>3}  {n:>6,}  {n / total:6.1%}  {bar(n / peak)}")
    print(f"  mean {ratings['rating'].mean():.2f}, "
          f"median {ratings['rating'].median():.1f}, "
          f"whole-star share {(ratings['rating'] % 1 == 0).mean():.1%}")


def sparsity(ratings: pd.DataFrame):
    section("Sparsity")
    n_users = ratings["userId"].nunique()
    n_movies = ratings["movieId"].nunique()
    cells = n_users * n_movies
    density = len(ratings) / cells
    print(f"  {n_users:,} users x {n_movies:,} movies = {cells:,} cells")
    print(f"  {len(ratings):,} ratings filled -> density {density:.2%}, "
          f"sparsity {1 - density:.2%}")

    per_user = ratings.groupby("userId").size()
    print(f"  ratings per user: min {per_user.min()}, "
          f"median {per_user.median():.0f}, max {per_user.max():,}")
    below = (per_user < MIN_RATINGS_TO_SPLIT).sum()
    print(f"  users below MIN_RATINGS_TO_SPLIT ({MIN_RATINGS_TO_SPLIT}): {below}")


def long_tail(ratings: pd.DataFrame):
    section("Popularity long tail")
    per_movie = ratings.groupby("movieId").size().sort_values(ascending=False)
    total = per_movie.sum()
    n = len(per_movie)

    for top_pct in (0.01, 0.10, 0.20):
        k = max(1, round(n * top_pct))
        share = per_movie.iloc[:k].sum() / total
        print(f"  top {top_pct:>4.0%} of movies ({k:,}) get {share:5.1%} of ratings")

    print(f"  ratings per movie: median {per_movie.median():.0f}, "
          f"max {per_movie.max():,}")
    print(f"  75th percentile (popularity's Bayesian 'm'): "
          f"{per_movie.quantile(0.75):.0f}")
    for k in (1, 2):
        print(f"  movies with exactly {k} rating(s): "
              f"{(per_movie == k).sum():,} ({(per_movie == k).mean():.1%})")
    dropped = (per_movie < MIN_RATINGS_PER_ITEM).sum()
    print(f"  movies dropped from item-CF similarity "
          f"(< {MIN_RATINGS_PER_ITEM} ratings): {dropped:,} ({dropped / n:.1%}), "
          f"holding {per_movie[per_movie < MIN_RATINGS_PER_ITEM].sum() / total:.1%} "
          f"of ratings")


def genres(movies: pd.DataFrame):
    section("Genres")
    exploded = movies["genre_list"].explode().dropna()
    counts = exploded.value_counts()
    peak = counts.max()
    for genre, n in counts.items():
        print(f"  {genre:<20} {n:>5,}  {bar(n / peak, 30)}")
    no_genre = (movies["genre_list"].str.len() == 0).sum()
    print(f"  movies with no genres listed: {no_genre}")
    print(f"  genres per movie: mean {movies['genre_list'].str.len().mean():.2f}")
    print(f"  movies with no parseable year: {movies['year'].isna().sum()}")


def tags(tags_df: pd.DataFrame, movies: pd.DataFrame):
    section("Tags")
    raw = tags_df["tag"].astype(str)
    cleaned = raw.str.lower().str.replace(" ", "_")
    print(f"  {len(tags_df):,} tag rows on {tags_df['movieId'].nunique():,} movies "
          f"({tags_df['movieId'].nunique() / len(movies):.1%} of the catalog)")
    print(f"  distinct tags: {raw.nunique():,} raw -> {cleaned.nunique():,} "
          f"after lowercasing + joining words")
    print(f"  multi-word tags: {raw.str.contains(' ').mean():.1%} of rows")

    per_movie = tags_df.groupby("movieId").size()
    print(f"  tags per tagged movie: median {per_movie.median():.0f}, "
          f"max {per_movie.max():,}")
    genres_per_movie = movies.set_index("movieId")["genre_list"].str.len()
    tagged = per_movie.index
    more_tags = (per_movie > genres_per_movie.reindex(tagged)).mean()
    print(f"  tagged movies with more tags than genres: {more_tags:.1%}")

    top = cleaned.value_counts().head(10)
    print("  most common tags: " + ", ".join(f"{t} ({n})" for t, n in top.items()))


if __name__ == "__main__":
    ratings = load_ratings()
    movies = load_movies()
    tags_df = load_tags()

    rating_distribution(ratings)
    sparsity(ratings)
    long_tail(ratings)
    genres(movies)
    tags(tags_df, movies)
