# Recomme To Me 🎬

Type in a movie you love, and watch five completely different
recommendation algorithms argue about what's like it. Comparing how the
algorithms think is the whole point — same data, same evaluation harness,
same interface, wildly different outputs. Skinned as a colorful,
hand-drawn-feeling scrapbook instead of a corporate dashboard.

Built on MovieLens `ml-latest-small`. Tier 1 (popularity baseline,
item-based collaborative filtering, content-based filtering (TF-IDF),
hand-rolled SGD matrix factorization, and a tunable CF/content hybrid) is
complete and evaluated. A secondary "Research Mode" page lets you browse
a real MovieLens viewer's history and per-algorithm picks instead — that's
what the Comparison Dashboard's accuracy numbers are measured against.
See **[docs/GUIDE.md](docs/GUIDE.md)** for the full writeup — what every
file does, the concepts and math behind each algorithm, the evaluation
methodology, how the project was actually built, and the real bugs and
tradeoffs hit along the way.

## Quickstart

```bash
python -m venv venv
source venv/Scripts/activate      # or venv\Scripts\activate.bat on Windows cmd.exe
pip install -r requirements.txt

python train_models.py            # trains + evaluates every algorithm (~1 min)
python api/app.py                 # http://localhost:5000
```
