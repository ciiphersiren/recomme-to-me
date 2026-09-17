// Shared helpers used by every page: API access, the mascot, the nav bar,
// the movie-search widget (the app's main entry point now), the viewed-list
// / local profile, and the scrapbook-style "poster" cards.

const API_BASE = "/api";

// The honest boundaries of the dataset, for the "we don't have that movie"
// message - MovieLens ml-latest-small, checked directly against the data.
const DATASET_MOVIE_COUNT = 9742;
const DATASET_YEAR_MAX = 2018;

const GENRE_COLORS = {
  Comedy: "#ffc93c", Romance: "#ff4d9d", Drama: "#8c6bff", Action: "#ff6b5e",
  Adventure: "#7bc043", "Sci-Fi": "#4fb0ff", Fantasy: "#b58cff", Animation: "#ffe066",
  Children: "#a0e07a", Horror: "#8a8a8a", Thriller: "#ff8a75", Crime: "#c9a15a",
  Documentary: "#7bd6a8", Musical: "#ff8fd1", War: "#b5a385", Western: "#e0b15a",
  Mystery: "#9b8fd6", "Film-Noir": "#9a9a9a", IMAX: "#6fcbe0",
};
const DEFAULT_GENRE_COLOR = "#ffd97d";

const GENRE_ICONS = {
  Comedy: "😂", Romance: "💘", Drama: "🎭", Action: "💥", Adventure: "🗺️",
  "Sci-Fi": "🚀", Fantasy: "🪄", Animation: "🎨", Children: "🧸", Horror: "👻",
  Thriller: "🔪", Crime: "🕵️", Documentary: "📽️", Musical: "🎵", War: "⚔️",
  Western: "🤠", Mystery: "🔍", "Film-Noir": "🕶️", IMAX: "🎬",
};
const DEFAULT_GENRE_ICON = "🍿";

const ALGO_COLORS = {
  popularity: "#ffc93c", item_cf: "#4fb0ff", content_based: "#7bc043",
  matrix_factorization: "#ff4d9d", hybrid: "#8c6bff",
  association_rules: "#ff6b5e", demographic: "#2ec4b6", knowledge_based: "#e0b15a",
  graph_pagerank: "#9b8fd6", bandit: "#ff8a75", markov_chain: "#6fcbe0",
};
function algoColor(name) { return ALGO_COLORS[name] || "#ffd97d"; }
function genreColor(genres) { return genres && genres.length ? (GENRE_COLORS[genres[0]] || DEFAULT_GENRE_COLOR) : DEFAULT_GENRE_COLOR; }
function genreIcon(genres) { return genres && genres.length ? (GENRE_ICONS[genres[0]] || DEFAULT_GENRE_ICON) : DEFAULT_GENRE_ICON; }

async function apiGet(path) {
  const res = await fetch(`${API_BASE}${path}`);
  if (!res.ok) throw new Error(`API error ${res.status} on ${path}`);
  return res.json();
}

// ---------- mascot (hand-drawn-feeling SVG, not a stock emoji-in-a-box) ----------

function mascotSVG(size) {
  // Simple on purpose: a circle, two dot eyes, a smile - the hand-drawn
  // wobble comes from the feTurbulence/feDisplacementMap filter, not from
  // complicated geometry. An earlier version added ear/hat shapes and
  // blush marks that just read as a messy blob at small sizes.
  return `
  <svg viewBox="0 0 100 100" width="${size}" height="${size}" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <filter id="sketchy${size}">
        <feTurbulence type="fractalNoise" baseFrequency="0.045" numOctaves="2" seed="7" result="noise"/>
        <feDisplacementMap in="SourceGraphic" in2="noise" scale="2.2"/>
      </filter>
    </defs>
    <g filter="url(#sketchy${size})">
      <circle cx="50" cy="50" r="36" fill="#ffc93c" stroke="#2b2a28" stroke-width="4"/>
      <circle cx="38" cy="46" r="5" fill="#2b2a28"/>
      <circle cx="62" cy="46" r="5" fill="#2b2a28"/>
      <path d="M34 60 Q50 76 66 60" fill="none" stroke="#2b2a28" stroke-width="4" stroke-linecap="round"/>
    </g>
  </svg>`;
}

// ---------- nav ----------

function renderNav(activePage) {
  const nav = document.getElementById("top-nav");
  if (!nav) return;
  const links = [
    { href: "index.html", label: "🎬 Pick a Movie", id: "home" },
    { href: "compare.html", label: "📊 Compare", id: "compare" },
    { href: "how-it-works.html", label: "💡 How It Works", id: "how" },
    { href: "research.html", label: "🔬 Research Mode", id: "research" },
  ];
  const name = getProfileName();
  // profile lives in its own corner chip, like the account button on most
  // sites, instead of being just another item in the nav-links row
  nav.innerHTML = `
    <a class="brand" href="index.html"><span class="brand-mascot">${mascotSVG(40)}</span>Recomme To Me</a>
    <div class="nav-right">
      <div class="nav-links">
        ${links.map(l => `<a href="${l.href}" class="${l.id === activePage ? "active" : ""}">${l.label}</a>`).join("")}
      </div>
      <a class="corner-profile ${activePage === "profile" ? "active" : ""}" href="profile.html">👤 ${name || "Guest"}</a>
    </div>
  `;
}

// ---------- seed movie persistence (shared across pages) ----------
// Deliberately persisted across reloads via localStorage (not sessionStorage)
// so picking a movie on Home carries over to Explorer/Compare - "Start over"
// buttons on those pages call clearSeedMovie() for anyone who wants a clean slate.

function saveSeedMovie(movie) {
  try { localStorage.setItem("recomme_seed_movie", JSON.stringify(movie)); } catch (e) { /* private mode etc - fine to skip */ }
}
function getSeedMovie() {
  try {
    const raw = localStorage.getItem("recomme_seed_movie");
    return raw ? JSON.parse(raw) : null;
  } catch (e) { return null; }
}
function clearSeedMovie() {
  try { localStorage.removeItem("recomme_seed_movie"); } catch (e) { /* fine to skip */ }
}

// ---------- local profile: cute name + viewed list ----------
// No accounts, no server-side storage - everything lives in this browser's
// localStorage. That means it's genuinely private and free to set up, but
// also genuinely easy to lose (clearing browser data wipes it); the profile
// page says so plainly rather than pretending it's durable.

function getProfileName() {
  try { return localStorage.getItem("recomme_profile_name") || ""; } catch (e) { return ""; }
}
function setProfileName(name) {
  try { localStorage.setItem("recomme_profile_name", name); } catch (e) { /* fine to skip */ }
}

function getViewedList() {
  try {
    const raw = localStorage.getItem("recomme_viewed");
    return raw ? JSON.parse(raw) : [];
  } catch (e) { return []; }
}
function isViewed(movieId) {
  return getViewedList().some(m => m.movieId === movieId);
}
function addToViewed(movie) {
  try {
    const list = getViewedList();
    if (list.some(m => m.movieId === movie.movieId)) return;
    list.unshift({ ...movie, addedAt: Date.now() });
    localStorage.setItem("recomme_viewed", JSON.stringify(list));
  } catch (e) { /* fine to skip */ }
}
function removeFromViewed(movieId) {
  try {
    const list = getViewedList().filter(m => m.movieId !== movieId);
    localStorage.setItem("recomme_viewed", JSON.stringify(list));
  } catch (e) { /* fine to skip */ }
}

// ---------- movie search widget ----------
// Wires an <input> + results dropdown to /api/movies/search, and calls
// onSelect(movie) when someone picks a result or a quick-pick chip.

function initMovieSearch({ inputEl, resultsEl, onSelect }) {
  let debounceTimer = null;

  inputEl.addEventListener("input", () => {
    clearTimeout(debounceTimer);
    const q = inputEl.value.trim();
    if (q.length < 2) { resultsEl.innerHTML = ""; resultsEl.hidden = true; return; }
    debounceTimer = setTimeout(async () => {
      const matches = await apiGet(`/movies/search?q=${encodeURIComponent(q)}&limit=8`);
      renderResults(matches, q);
    }, 200);
  });

  document.addEventListener("click", (e) => {
    if (!resultsEl.contains(e.target) && e.target !== inputEl) resultsEl.hidden = true;
  });

  function renderResults(matches, query) {
    if (!matches.length) {
      // Honest about *why* nothing matched, not just "check your spelling"
      // - this is a fixed research dataset, not a live movie database.
      resultsEl.innerHTML = `
        <div class="result-row" style="cursor:default;">
          No luck with "${query}". This app only knows the ${DATASET_MOVIE_COUNT.toLocaleString()}
          movies in the MovieLens research dataset, and it stops in ${DATASET_YEAR_MAX} -
          so anything newer, or fairly obscure even before then, just isn't in here.
          Try a well-known title from ${DATASET_YEAR_MAX} or earlier.
        </div>`;
      resultsEl.hidden = false;
      return;
    }
    resultsEl.innerHTML = matches.map(m => `
      <div class="result-row" data-id="${m.movieId}">
        ${m.title}
        <span class="meta">${(m.genres || []).slice(0, 3).join(" · ") || "Mystery genre"}${m.year ? " · " + m.year : ""}</span>
      </div>
    `).join("");
    resultsEl.hidden = false;
    resultsEl.querySelectorAll(".result-row[data-id]").forEach((row, i) => {
      row.addEventListener("click", () => {
        resultsEl.hidden = true;
        inputEl.value = "";
        onSelect(matches[i]);
      });
    });
  }
}

// ---------- poster card ----------
// onMarkViewed: pass to show a "seen it" button that adds the movie to the
// local viewed list (used on the recommendation pages).
// onRemoveViewed: pass to show a "remove" button instead (used on the
// profile page's viewed-list grid).

function posterCard({ movieId, title, genres, year, score, scoreLabel, onMarkViewed, onRemoveViewed }) {
  const div = document.createElement("div");
  div.className = "poster";
  div.innerHTML = `
    <div class="poster-art" style="background:${genreColor(genres)}">${genreIcon(genres)}</div>
    <div class="poster-title">${title}</div>
    <div class="poster-meta">${(genres || []).slice(0, 2).join(" · ") || "Mystery genre"}${year ? " · " + year : ""}</div>
    ${score !== undefined && score !== "" ? `<span class="poster-score">${scoreLabel || "score"} ${score}</span>` : ""}
  `;
  if (onMarkViewed) {
    const btn = document.createElement("button");
    btn.className = "ghost poster-action";
    btn.textContent = "👁 Seen it";
    btn.addEventListener("click", () => {
      addToViewed({ movieId, title, genres, year });
      onMarkViewed();
    });
    div.appendChild(btn);
  }
  if (onRemoveViewed) {
    const btn = document.createElement("button");
    btn.className = "ghost poster-action";
    btn.textContent = "✕ Remove";
    btn.addEventListener("click", () => {
      removeFromViewed(movieId);
      onRemoveViewed();
    });
    div.appendChild(btn);
  }
  return div;
}

function emptyState(emoji, title, subtitle) {
  const div = document.createElement("div");
  div.className = "empty-state";
  div.innerHTML = `<span class="big-emoji">${emoji}</span><strong>${title}</strong><p>${subtitle || ""}</p>`;
  return div;
}

function loadingBlock(message) {
  const div = document.createElement("div");
  div.className = "loading";
  div.textContent = message || "Whipping up recommendations...";
  return div;
}
