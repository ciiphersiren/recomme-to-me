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
