# Recomme To Me

```
   .-""""""-.
  /  o    o  \      "what's like THIS one?"
 |     ..     |
  \  '----'  /
   '-.____.-'
```

Type in a movie you like. Five different recommendation algorithms each
take a swing at "what's similar to this?", using the same MovieLens data
and the same evaluation rules, so what you see on screen is genuinely
different approaches to the same problem, not just different labels on
the same output.

Skinned like a scrapbook - warm paper background, thick ink outlines,
hard offset shadows, a hand-drawn mascot - on purpose, instead of the
usual pastel rounded-card dashboard look.

## What's in here

Built on MovieLens `ml-latest-small`. Tier 1 is done:

- Popularity baseline (Bayesian-weighted rating)
- Item-based collaborative filtering (adjusted cosine similarity)
- Content-based filtering (TF-IDF over genres + tags)
- Matrix factorization (hand-rolled SGD, no library)
- A tunable hybrid blend of the CF and content-based models

There's also a Research Mode page for browsing an existing MovieLens
user's rating history and seeing each algorithm's picks for them - this
is what the Comparison Dashboard's accuracy numbers are actually
measured against.

## The data, and how it's prepared

Numbers below come from [`data/eda.py`](data/eda.py) (`python -m data.eda`
reprints all of them). Loading and cleaning live in
[`data/loader.py`](data/loader.py), so every algorithm and the
evaluation code see exactly the same data.

### What MovieLens looks like

**Ratings skew positive.** 100,836 ratings on a 0.5-5 scale, mean 3.50.
4.0 is the most common rating (26.6%), then 3.0 (19.9%); only 13.5% of
ratings are 2.0 or lower. 70% are whole stars, so people mostly ignore
the half steps.

**The user-movie matrix is 98.3% empty.** 610 users x 9,724 movies is
5.9M cells, and only 1.7% are filled. Every user has at least 20
ratings (median 70, max 2,698), so the sparsity comes from the movie
side, not from inactive users.

**Popularity has a long tail.** The top 10% of movies get 60% of all
ratings, and the top 20% get 77%. The median movie has just 3 ratings,
and 35% of movies have exactly one.

**Genres are lopsided too.** Drama (4,361 movies) and Comedy (3,756)
dwarf everything else, while Film-Noir has 87. Movies average 2.26
genres; 34 have none listed.

**Tags are thin.** Only 16% of movies have any tags at all, and a
tagged movie's median is 1 tag. The single most common tag is
`in_netflix_queue` (131 uses), which is someone's personal bookkeeping,
not a description of the movie.

### What the code does about it

**Cleaning**

- Genres arrive as `"Adventure|Animation|Comedy"` and are split into a
  list once, up front. `(no genres listed)` becomes an empty list
  instead of a fake genre.
- The release year is pulled out of the title (`"Toy Story (1995)"` ->
  `1995`). 13 titles have no parseable year.
- Tags are lowercased and multi-word tags joined with underscores
  (`"time travel"` -> `time_travel`), so TF-IDF treats them as one
  token. 38% of tag rows are multi-word, and this merges 1,589 distinct
  raw tags down to 1,475.

**The long tail, in the popularity model**

Ranking by raw average would put a movie with one 5-star rating above
films with hundreds. With 35% of movies sitting at exactly one rating,
that isn't an edge case. The popularity baseline uses a Bayesian
weighted rating instead, pulling low-count movies toward the catalog
average. The "trustworthy" threshold is the 75th percentile of rating
counts, which works out to 9 ratings.

**The long tail, in item-based CF**

Item-CF ignores movies with fewer than 3 ratings when computing
similarity (`MIN_RATINGS_PER_ITEM`), because with one or two raters
"similar" is just noise. That cuts 48.8% of movies from the similarity
matrix but only 6.0% of ratings, so almost all of the co-rating signal
survives while the matrix roughly halves. Pruned movies can still be
recommended through the popularity fallback.

**Train/test split**

The split is per user and ordered by time: each user's most recent 20%
of ratings become test data. A random row split would let a rating
from next week help predict one from last week, which quietly inflates
accuracy. The loader also keeps users with fewer than 5 ratings
entirely in training (`MIN_RATINGS_TO_SPLIT`); in `ml-latest-small`
that never triggers, since every user has at least 20, but it guards
against other MovieLens versions.

**Balancing genres and tags**

In the content-based model, genres are repeated three times in each
movie's text document so a long tag list can't drown them out. The EDA
shows that only matters for a minority: 21% of tagged movies (about 3%
of the catalog) have more tags than genres. For the other 84% of
movies, which have no tags, content-based filtering is genres alone.

### Known gaps

- Noise tags like `in_netflix_queue` aren't filtered out yet. TF-IDF
  down-weights them for being common, but they'd be better removed.
- With tags this sparse, content-based recommendations for most movies
  are driven by 19 genres, which is a coarse signal.

## Running it

```bash
python -m venv venv
source venv/Scripts/activate      # or venv\Scripts\activate.bat on Windows cmd.exe
pip install -r requirements.txt

python train_models.py            # trains + evaluates every algorithm, ~1 min
python api/app.py                 # http://localhost:5000
```

Re-run `train_models.py` after touching any algorithm's code or the
dataset - the API only reads the pickled results, it never retrains
itself.
