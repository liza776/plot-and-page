import html
import json
import os
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import streamlit as st

# ============================================================
# PAGE CONFIGURATION & PATH SETUP
# ============================================================

st.set_page_config(
    page_title="Plot & Page",
    page_icon="🎬",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in locals() else os.getcwd()

def get_path(filename):
    local_path = os.path.join(BASE_DIR, filename)
    return local_path if os.path.exists(local_path) else filename

if "content_type" not in st.session_state:
    st.session_state.content_type = None

ACCENT = "#FF8FB1" if st.session_state.content_type == "book" else "#FFD166"

# ============================================================
# DESIGN SYSTEM: "NIGHT AT THE BOX OFFICE"
# ============================================================

DESIGN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600..800&family=Figtree:wght@400;500;600;700&display=swap');

:root {
    --midnight: #15122B;
    --surface: #1E1A3C;
    --surface-2: #282352;
    --line: rgba(245, 241, 255, 0.16);
    --text: #F5F1FF;
    --text-2: #B8B2D9;
    --text-3: #8D86B8;
    --ink: #1A1433;
    --popcorn: #FFD166;
    --bubblegum: #FF8FB1;
    --accent: __ACCENT__;
    --display: 'Bricolage Grotesque', 'Trebuchet MS', sans-serif;
    --body: 'Figtree', system-ui, sans-serif;
}

header[data-testid="stHeader"], footer, #MainMenu { display: none !important; }

.stApp {
    background-color: var(--midnight);
    background-image: radial-gradient(rgba(245, 241, 255, 0.07) 1px, transparent 1.2px);
    background-size: 24px 24px;
    font-family: var(--body);
    color: var(--text);
}

.block-container {
    max-width: 1080px;
    padding-top: 1.75rem !important;
    padding-bottom: 5rem !important;
}

.wordmark {
    display: flex;
    align-items: center;
    gap: 7px;
    font-family: var(--display);
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.02em;
}

.wordmark .amp {
    display: inline-grid;
    place-items: center;
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: var(--accent);
    color: var(--ink);
    font-size: 17px;
    transform: rotate(-10deg);
}

.hero {
    font-family: var(--display);
    font-size: clamp(38px, 6.4vw, 72px);
    font-weight: 800;
    line-height: 1;
    letter-spacing: -0.03em;
    max-width: 16ch;
    margin: 26px 0 14px;
}

.hero-sub {
    color: var(--text-2);
    font-size: 18px;
    line-height: 1.5;
    max-width: 46ch;
    margin-bottom: 30px;
}

.trail {
    display: grid;
    grid-auto-flow: column;
    grid-auto-columns: 1fr;
    gap: 10px;
    margin: 6px 0 28px;
}

.trail-step { display: flex; flex-direction: column; gap: 8px; min-width: 0; }

.trail-bar {
    height: 6px;
    border-radius: 99px;
    background: rgba(245, 241, 255, 0.14);
}

.trail-step.done .trail-bar { background: var(--accent); }

.trail-step.active .trail-bar {
    background: linear-gradient(90deg, var(--accent) 55%, rgba(245, 241, 255, 0.14) 55%);
}

.trail-label {
    font-size: 13px;
    font-weight: 600;
    color: var(--text-3);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.trail-step.done .trail-label { color: var(--text-2); }
.trail-step.done .trail-label::before { content: "✓ "; color: var(--accent); }
.trail-step.active .trail-label { color: var(--text); font-weight: 700; }

.q {
    font-family: var(--display);
    font-size: clamp(26px, 3.6vw, 40px);
    font-weight: 800;
    line-height: 1.1;
    letter-spacing: -0.02em;
    margin: 4px 0 26px;
}

.st-key-choose_movie { --accent: var(--popcorn); }
.st-key-choose_book { --accent: var(--bubblegum); }

.stButton > button {
    width: 100%;
    min-height: 104px;
    padding: 18px 22px;
    justify-content: flex-start;
    background: var(--surface);
    color: var(--text) !important;
    border: 1.5px solid var(--line);
    border-radius: 16px;
    box-shadow: 0 0 0 var(--accent);
    transition: transform 0.14s ease, box-shadow 0.14s ease, border-color 0.14s ease;
}

.stButton > button > div { width: 100%; justify-content: flex-start !important; }

.stButton > button p {
    font-family: var(--body);
    font-size: 15px;
    font-weight: 500;
    line-height: 1.4;
    color: var(--text-2) !important;
    text-align: left;
    white-space: pre-wrap;
    margin: 0;
}

.stButton > button p strong {
    font-family: var(--display);
    font-size: 21px;
    font-weight: 800;
    letter-spacing: -0.01em;
    color: var(--text) !important;
}

.stButton > button:hover {
    background: var(--surface-2) !important;
    border-color: var(--accent) !important;
    transform: translate(-3px, -3px);
    box-shadow: 5px 5px 0 var(--accent);
}

.stButton > button:active { transform: translate(0, 0); box-shadow: 0 0 0 var(--accent); }
.stButton > button:focus-visible { outline: 3px solid var(--accent); outline-offset: 3px; }

.st-key-choose_movie button, .st-key-choose_book button { min-height: 176px; padding: 26px 28px; }
.st-key-choose_movie button p, .st-key-choose_book button p { font-size: 17px; }
.st-key-choose_movie button p strong, .st-key-choose_book button p strong { font-size: 34px; }

.st-key-back_movie_step button, .st-key-back_book_step button {
    width: auto !important;
    min-height: 36px !important;
    padding: 4px 12px 4px 8px !important;
    margin: 8px 0 14px -8px !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    transform: none !important;
}

.st-key-back_movie_step button p, .st-key-back_book_step button p {
    font-size: 15px !important;
    font-weight: 600 !important;
    color: var(--text-2) !important;
}

.st-key-back_movie_step button:hover, .st-key-back_book_step button:hover p { color: var(--accent) !important; }

.st-key-recommend_movies button, .st-key-recommend_books button {
    width: min(100%, 340px) !important;
    min-height: 60px !important;
    margin: 6px 0 18px !important;
    justify-content: center;
    background: var(--accent) !important;
    border: 2px solid var(--ink) !important;
    box-shadow: 5px 5px 0 var(--text) !important;
}

.st-key-recommend_movies button > div, .st-key-recommend_books button > div { justify-content: center !important; }

.st-key-recommend_movies button p, .st-key-recommend_books button p {
    font-family: var(--display) !important;
    font-size: 20px !important;
    font-weight: 800 !important;
    color: var(--ink) !important;
    text-align: center;
}

.st-key-recommend_movies button:hover, .st-key-recommend_books button:hover {
    background: var(--accent) !important;
    transform: translate(-2px, -2px);
    box-shadow: 7px 7px 0 var(--text) !important;
}

.st-key-recommend_movies button:active, .st-key-recommend_books button:active {
    transform: translate(3px, 3px);
    box-shadow: 2px 2px 0 var(--text) !important;
}

.st-key-start_again_movie button, .st-key-start_again_book button {
    width: auto !important;
    min-height: 48px !important;
    padding: 8px 22px !important;
    margin: 20px 0 10px !important;
    justify-content: center;
}

.st-key-start_again_movie button p, .st-key-start_again_book button p {
    font-family: var(--display) !important;
    font-size: 17px !important;
    font-weight: 700 !important;
    color: var(--text) !important;
}

.recap { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: -6px 0 30px; }
.recap-title { font-size: 13px; font-weight: 600; color: var(--text-3); margin-right: 4px; }

.recap-chip {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 13px;
    font-weight: 600;
    color: var(--text-2);
}

.empty {
    border: 2px dashed var(--line);
    border-radius: 16px;
    padding: 22px 24px;
    margin-top: 6px;
    color: var(--text-2);
    font-size: 16px;
    line-height: 1.55;
}

.empty b { color: var(--text); }

.pp-card {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 210px;
    box-sizing: border-box;
    padding: 22px;
    margin-bottom: 22px;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 14px;
    transition: border-color 0.16s ease, background-color 0.16s ease;
}

.pp-card:hover { border-color: var(--accent); background: var(--surface-2); }

.pp-meta { display: flex; justify-content: space-between; align-items: center; gap: 10px; min-height: 26px; }
.pp-genres { display: flex; flex-wrap: wrap; gap: 6px; }

.pp-pill {
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 12px;
    font-weight: 600;
    color: var(--text-2);
}

.pp-badge {
    flex: 0 0 auto;
    border: 1px solid var(--accent);
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 12px;
    font-weight: 700;
    color: var(--accent);
}

.pp-title {
    font-family: var(--display);
    font-size: 23px;
    font-weight: 800;
    line-height: 1.12;
    letter-spacing: -0.015em;
    color: var(--text);
    margin: 16px 0 6px;
    min-height: 52px;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

.pp-by {
    font-size: 14px;
    font-weight: 600;
    color: var(--text-2);
    margin-bottom: 4px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.pp-foot {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-top: 16px;
    padding-top: 14px;
    border-top: 1px solid var(--line);
    font-size: 13px;
    font-weight: 600;
    color: var(--text-2);
}

.pp-foot-right { color: var(--text-3); text-align: right; }

@media (prefers-reduced-motion: reduce) {
    .stButton > button, .pp-card { transition: none !important; }
}
</style>
"""

st.markdown(DESIGN_CSS.replace("__ACCENT__", ACCENT), unsafe_allow_html=True)

# ============================================================
# UI HELPERS
# ============================================================

def render_step_tracker(steps, current_step):
    items = []
    for idx, name in enumerate(steps, 1):
        state = "done" if idx < current_step else "active" if idx == current_step else ""
        aria = ' aria-current="step"' if state == "active" else ""
        items.append(
            f'<div class="trail-step {state}"{aria}>'
            f'<span class="trail-bar"></span>'
            f'<span class="trail-label">{html.escape(name)}</span></div>'
        )
    st.markdown(f'<div class="trail">{"".join(items)}</div>', unsafe_allow_html=True)


def heading(text):
    st.markdown(
        f'<div class="q" role="heading" aria-level="2">{html.escape(text, quote=False)}</div>',
        unsafe_allow_html=True,
    )


def pick_label(options, value):
    for label, val in options.items():
        if val == value:
            return label.split("\n")[0].replace("*", "").strip()
    return ""


def recap_html(labels):
    chips = "".join(f'<span class="recap-chip">{html.escape(l)}</span>' for l in labels if l)
    return f'<div class="recap"><span class="recap-title">Your picks</span>{chips}</div>'


def masthead(full):
    st.markdown('<div class="wordmark">Plot<span class="amp">&amp;</span>Page</div>', unsafe_allow_html=True)
    if full:
        st.markdown(
            '<div class="hero">What are we in the mood for?</div>'
            '<div class="hero-sub">Answer a few quick questions and we’ll pick something to watch or read.</div>',
            unsafe_allow_html=True,
        )

# ============================================================
# MOVIE DATA LOADER & MODEL
# ============================================================

def _flatten_names(value):
    if isinstance(value, str):
        text = value.strip()
        if not text.startswith("["):
            return value
        try:
            value = json.loads(text)
        except ValueError:
            return value
    if isinstance(value, list):
        names = [str(v.get("name", "")) if isinstance(v, dict) else str(v) for v in value]
        return " ".join(n for n in names if n)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value)


@st.cache_data
def load_movie_data():
    cols_base = ["id", "title", "genres", "keywords", "cast", "director", "year", "source", "rating", "votes"]
    global_df = pd.DataFrame(columns=cols_base)
    global_path = get_path("movie_dataset.csv.gz") if os.path.exists(get_path("movie_dataset.csv.gz")) else get_path("tmdb_5000_movies.csv")
    if os.path.exists(global_path):
        raw_global = pd.read_csv(global_path, low_memory=False)
        raw_global = raw_global.loc[:, ~raw_global.columns.str.startswith("Unnamed")].copy()
        for c in ["genres", "keywords", "cast", "director"]:
            if c in raw_global.columns:
                raw_global[c] = raw_global[c].apply(_flatten_names)

        global_year_column = None
        for col in ["release_date", "release_year", "year", "year_of_release"]:
            if col in raw_global.columns:
                global_year_column = col
                break

        if global_year_column is not None:
            if "release_date" in global_year_column.lower():
                global_year = pd.to_numeric(
                    raw_global[global_year_column].astype(str).str.extract(r"(?:^|\D)((?:18|19|20)\d{2})(?:\D|$)")[0],
                    errors="coerce",
                )
                global_year = global_year.where(global_year <= 2026)
            else:
                global_year = pd.to_numeric(raw_global[global_year_column], errors="coerce")
        else:
            global_year = pd.Series([""] * len(raw_global))

        for c in ["id", "title", "genres", "keywords", "cast", "director"]:
            if c not in raw_global.columns:
                raw_global[c] = ""
        global_df = raw_global[["id", "title", "genres", "keywords", "cast", "director"]].copy()
        global_df["year"] = global_year
        global_df["source"] = "Global"

        vote_avg_col = next((c for c in ["vote_average", "rating", "imdb_rating"] if c in raw_global.columns), None)
        global_df["rating"] = pd.to_numeric(raw_global[vote_avg_col], errors="coerce").fillna(6.0) if vote_avg_col else 6.0

        vote_cnt_col = next((c for c in ["vote_count", "votes", "num_votes"] if c in raw_global.columns), None)
        global_df["votes"] = pd.to_numeric(raw_global[vote_cnt_col], errors="coerce").fillna(100) if vote_cnt_col else 100

    desi_df = pd.DataFrame(columns=cols_base)
    desi_path = get_path("bollywood_full.csv") if os.path.exists(get_path("bollywood_full.csv")) else get_path("movies.csv")
    if os.path.exists(desi_path):
        raw_desi = pd.read_csv(desi_path).fillna("")
        if "imdb_id" in raw_desi.columns:
            raw_desi = raw_desi.drop_duplicates(subset="imdb_id", keep="first")
        raw_desi = raw_desi.rename(columns={"imdb_id": "id", "title_x": "title", "actors": "cast"})
        for col in ["keywords", "director"]:
            if col not in raw_desi.columns:
                raw_desi[col] = ""

        plot_cols = [c for c in ("summary", "story") if c in raw_desi.columns]
        if plot_cols:
            plot_text = raw_desi[plot_cols].astype(str).agg(" ".join, axis=1)
            raw_desi["keywords"] = raw_desi["keywords"].astype(str) + " " + plot_text

        if "year_of_release" in raw_desi.columns:
            raw_desi["year"] = pd.to_numeric(raw_desi["year_of_release"], errors="coerce")
        else:
            raw_desi["year"] = ""

        raw_desi["source"] = "Desi"
        for c in ["id", "title", "genres", "keywords", "cast", "director"]:
            if c not in raw_desi.columns:
                raw_desi[c] = ""
        desi_df = raw_desi[["id", "title", "genres", "keywords", "cast", "director", "source", "year"]].copy()

        d_rating_col = next((c for c in ["imdb_rating", "rating", "score"] if c in raw_desi.columns), None)
        desi_df["rating"] = pd.to_numeric(raw_desi[d_rating_col], errors="coerce").fillna(6.0) if d_rating_col else 6.0

        d_votes_col = next((c for c in ["imdb_votes", "votes", "num_votes"] if c in raw_desi.columns), None)
        if d_votes_col:
            v_clean = raw_desi[d_votes_col].astype(str).str.replace(",", "", regex=False).str.strip()
            desi_df["votes"] = pd.to_numeric(v_clean, errors="coerce").fillna(500)
        else:
            desi_df["votes"] = 500

    recent_df = pd.DataFrame(columns=cols_base)
    recent_path = get_path("recent_movies_2024_2026.json")
    if os.path.exists(recent_path):
        try:
            with open(recent_path, "r") as f:
                recent_raw = json.load(f)
            raw_rec = pd.DataFrame(recent_raw)
            raw_rec = raw_rec.rename(columns={"release_year": "year", "synopsis": "keywords"})
            for c in ["genres", "keywords", "cast", "director"]:
                if c in raw_rec.columns:
                    raw_rec[c] = raw_rec[c].apply(_flatten_names)
            raw_rec["id"] = ["rec_" + str(i) for i in range(len(raw_rec))]
            raw_rec["source"] = "Global"

            for c in ["id", "title", "genres", "keywords", "cast", "director", "source", "year"]:
                if c not in raw_rec.columns:
                    raw_rec[c] = ""
            recent_df = raw_rec[["id", "title", "genres", "keywords", "cast", "director", "source", "year"]].copy()
            recent_df["rating"] = 7.0
            recent_df["votes"] = 5000
        except Exception:
            recent_df = pd.DataFrame()

    df = pd.concat([global_df, desi_df, recent_df], ignore_index=True)
    df = df.fillna("")

    for col in ["genres", "keywords", "cast", "director"]:
        df[col] = df[col].astype(str).str.replace("|", " ", regex=False).str.replace(",", " ", regex=False)

    df["title"] = df["title"].astype(str).apply(
        lambda x: re.sub(r"\s*\((?:\d{4}\s+)?(?:film|movie)\)", "", x, flags=re.IGNORECASE).strip()
    )

    df["year_numeric"] = pd.to_numeric(df["year"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(6.0)
    df["votes"] = pd.to_numeric(df["votes"], errors="coerce").fillna(100)

    df["tags"] = (
        df["genres"].astype(str) + " " + df["keywords"].astype(str) + " " + df["cast"].astype(str) + " " + df["director"].astype(str)
    ).str.lower()
    return df

@st.cache_resource
def create_movie_model(df):
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(df["tags"])
    model = NearestNeighbors(n_neighbors=min(6, len(df)), metric="cosine", algorithm="brute")
    model.fit(tfidf_matrix)
    return tfidf, model

movie_df = load_movie_data()
movie_tfidf, movie_model = create_movie_model(movie_df)

franchise_pattern = r"\b(?:part|chapter|episode|vol|volume|returns|reloaded|rises|revenge|origins|legacy|ii|iii|iv|v|vi|vii|viii|ix|x|2|3|4|5|6|7|8|9|10)\b"
movie_df["is_franchise"] = movie_df["title"].astype(str).str.lower().str.contains(franchise_pattern, regex=True, na=False)

# ============================================================
# BOOK DATA LOADER & MODEL
# ============================================================

@st.cache_data
def load_book_data():
    frames = []
    gr_path = get_path("goodreads_data.csv")
    hi_path = get_path("hindi_books.csv")
    
    if os.path.exists(gr_path):
        frames.append(pd.read_csv(gr_path))
    if os.path.exists(hi_path):
        frames.append(pd.read_csv(hi_path))

    if not frames:
        return pd.DataFrame()

    b_df = pd.concat(frames, ignore_index=True)
    b_df = b_df.loc[:, ~b_df.columns.str.startswith("Unnamed")].copy()

    b_df["title"] = b_df["Book"].fillna("").astype(str).str.strip()
    b_df["author"] = b_df["Author"].fillna("Unknown").astype(str).str.strip()
    b_df["description"] = b_df["Description"].fillna("").astype(str).str.strip()

    def clean_genres(raw_val):
        cleaned = re.sub(r"[\[\]\'\"]", "", str(raw_val))
        return cleaned.strip()

    b_df["genres_clean"] = b_df["Genres"].apply(clean_genres)
    b_df["rating"] = pd.to_numeric(b_df["Avg_Rating"], errors="coerce").fillna(0.0)

    cleaned_num = b_df["Num_Ratings"].astype(str).str.replace(",", "", regex=False).str.strip()
    b_df["num_ratings_numeric"] = pd.to_numeric(cleaned_num, errors="coerce").fillna(0)

    series_regex = r"(?:\(.*#\d+.*\)|(?:\b(?:book|vol|volume|part)\s+\d+\b))"
    b_df["is_series"] = b_df["title"].str.lower().str.contains(series_regex, regex=True, na=False)
    b_df["display_title"] = b_df["title"].apply(lambda x: re.sub(r"\s*\(.*?\)", "", x).strip())

    b_df["tags"] = (
        b_df["genres_clean"] + " " + b_df["genres_clean"] + " " + b_df["description"] + " " + b_df["author"]
    ).str.lower()
    return b_df

@st.cache_resource
def create_book_model(b_df):
    if b_df.empty:
        return None, None
    tfidf = TfidfVectorizer(stop_words="english", max_features=12000)
    tfidf_mat = tfidf.fit_transform(b_df["tags"])
    model = NearestNeighbors(n_neighbors=min(60, len(b_df)), metric="cosine", algorithm="brute")
    model.fit(tfidf_mat)
    return tfidf, model

book_df = load_book_data()
book_tfidf, book_model = create_book_model(book_df)

# ============================================================
# RESULT CARD BUILDERS
# ============================================================

def _card(title, byline, pills, badge, foot_left, foot_right):
    pills_html = "".join(f'<span class="pp-pill">{html.escape(t.title())}</span>' for t in pills)
    badge_html = f'<span class="pp-badge">{html.escape(badge)}</span>' if badge else ""
    byline_html = f'<div class="pp-by">{html.escape(byline)}</div>' if byline else ""
    foot_right_html = f'<span class="pp-foot-right">{html.escape(foot_right)}</span>' if foot_right else ""
    return (
        f'<div class="pp-card">'
        f"<div>"
        f'<div class="pp-meta"><div class="pp-genres">{pills_html}</div>{badge_html}</div>'
        f'<div class="pp-title">{html.escape(str(title))}</div>'
        f"{byline_html}"
        f"</div>"
        f'<div class="pp-foot"><span>{html.escape(foot_left)}</span>{foot_right_html}</div>'
        f"</div>"
    )


def movie_card_html(title, raw_genres, vibe, source, year=None, index=0):
    tokens = [t for t in re.split(r"[\s|,·]+", str(raw_genres).strip()) if t.strip()][:2] or ["Film"]
    try:
        year_txt = str(int(float(year)))
    except (TypeError, ValueError):
        year_txt = "Classic"
    return _card(title, "", tokens, source, f"✦ {vibe}", year_txt)


def book_card_html(title, author, raw_genres, rating, index=0):
    tokens = [t.strip() for t in str(raw_genres).split(",") if t.strip()][:2] or ["Book"]
    return _card(title, f"by {author}", tokens, "", f"★ {float(rating):.2f}", "")

# ============================================================
# MOVIE RECOMMENDATION LOGIC (6 CARDS)
# ============================================================

def get_region_catalog(region):
    if region == "Desi":
        return movie_df[movie_df["source"] == "Desi"].copy()
    if region == "Global":
        return movie_df[movie_df["source"] == "Global"].copy()
    return movie_df.copy()

def get_movie_genre_pool(allowed_genres, catalog_df=None):
    allowed = set(allowed_genres)
    catalog = movie_df if catalog_df is None else catalog_df

    def has_overlap(genre_text):
        tokens = set(re.findall(r"[a-z]+", str(genre_text).lower()))
        return bool(tokens.intersection(allowed))

    return catalog[catalog["genres"].apply(has_overlap)].copy()

def rank_movies_with_knn(candidate_df, query):
    if candidate_df.empty:
        return pd.DataFrame()
    cand_matrix = movie_tfidf.transform(candidate_df["tags"])
    query_vector = movie_tfidf.transform([query])
    k_val = min(len(candidate_df), 150)
    local_knn = NearestNeighbors(n_neighbors=k_val, metric="cosine", algorithm="brute")
    local_knn.fit(cand_matrix)
    distances, indices = local_knn.kneighbors(query_vector)
    
    results = candidate_df.iloc[indices[0]].copy()
    results["distance"] = distances[0]
    
    # Blended scoring: balance cosine closeness with rating and audience popularity
    results["blended_score"] = (
        (results["rating"] * 1.2)
        + np.log1p(results["votes"])
        - (results["distance"] * 4.0)
    )
    return results.sort_values(by="blended_score", ascending=False)

ERA_RANGES = {
    "classic": (None, 1959),  # Pre-1960s
    "golden": (1960, 1979),   # 1960s – 1970s
    "retro": (1980, 1999),    # 1980s – 1990s
    "modern": (2000, 2026),   # 2000s – Present
}

def filter_by_era(pool_df, era):
    if era not in ERA_RANGES or pool_df.empty:
        return pool_df.copy()
    lo, hi = ERA_RANGES[era]
    years = pool_df["year_numeric"]
    mask = years.notna()
    if lo is not None:
        mask &= years >= lo
    if hi is not None:
        mask &= years <= hi
    return pool_df[mask].copy()


def get_movie_recommendations():
    q1 = st.session_state.q1
    q2 = st.session_state.q2
    q3 = st.session_state.q3
    q4 = st.session_state.get("q4", "modern")

    if q1 is None or q2 is None:
        return pd.DataFrame()

    if q2 == "Desi" and q4 != "modern":
        q3 = None

    vibe_genres = {
        "action adventure crime": ["action", "adventure", "crime"],
        "mystery horror thriller": ["mystery", "horror", "thriller"],
        "romance drama": ["romance", "drama"],
        "comedy funny laugh humor": ["comedy"],
        # Desi vibes
        "romance drama musical love song": ["romance", "drama", "musical"],
        "action crime thriller masala revenge": ["action", "crime", "thriller"],
        "comedy funny laughter humor slapstick entertainer": ["comedy"],
        "mystery thriller crime suspense noir": ["mystery", "thriller", "crime"],
    }
    allowed_genres = vibe_genres.get(q1, [])
    catalog = get_region_catalog(q2)
    genre_pool = get_movie_genre_pool(allowed_genres, catalog)
    if genre_pool.empty:
        genre_pool = catalog.copy()

    def run_source_pipeline(pool_df):
        return rank_movies_with_knn(pool_df, q1)

    recommendations = []
    seen_titles = set()

    def harvest(df_candidates):
        for _, movie in df_candidates.iterrows():
            title_key = str(movie["title"]).strip().lower()
            if title_key not in seen_titles:
                seen_titles.add(title_key)
                recommendations.append(movie)
            if len(recommendations) >= 6:
                break

    era_genre_pool = filter_by_era(genre_pool, q4)
    if q3 == "Standalone":
        preferred_pool = era_genre_pool[era_genre_pool["is_franchise"] == False].copy()
    elif q3 == "Franchise":
        preferred_pool = era_genre_pool[era_genre_pool["is_franchise"] == True].copy()
    else:
        preferred_pool = era_genre_pool

    for era_pool in (preferred_pool, era_genre_pool, filter_by_era(catalog, q4)):
        if len(recommendations) >= 6:
            break
        if not era_pool.empty:
            harvest(run_source_pipeline(era_pool))

    if not recommendations:
        return pd.DataFrame()
    return pd.DataFrame(recommendations).head(6)

# ============================================================
# BOOK RECOMMENDATION LOGIC (6 CARDS)
# ============================================================

def get_book_recommendations():
    if book_df.empty or book_tfidf is None:
        return pd.DataFrame()

    bq1 = st.session_state.get("bq1")
    bq2 = st.session_state.get("bq2")
    bq3 = st.session_state.get("bq3")

    if not bq1 or not bq2 or not bq3:
        return pd.DataFrame()

    genre_keywords = {
        "Romance": ["romance", "contemporary romance", "love", "relationships"],
        "Fantasy": ["fantasy", "magic", "paranormal", "adventure", "mythology", "fairy"],
        "Mystery & Thriller": ["mystery", "thriller", "crime", "suspense", "detective"],
        "Horror & Paranormal": ["horror", "paranormal", "gothic", "supernatural", "dark fantasy"],
        "Fiction & Classics": ["classics", "historical fiction", "fiction", "literature", "novels", "hindi literature"],
        "Nonfiction & Real Life": ["nonfiction", "biography", "memoir", "history", "philosophy", "science"],
    }

    target_keywords = genre_keywords.get(bq1, ["fiction"])
    pattern = "|".join([re.escape(k) for k in target_keywords])

    genre_filtered = book_df[
        book_df["genres_clean"].str.lower().str.contains(pattern, regex=True, na=False)
    ].copy()
    if len(genre_filtered) < 25:
        genre_filtered = book_df.copy()

    if bq2 == "Standalone":
        commitment_filtered = genre_filtered[genre_filtered["is_series"] == False].copy()
        if len(commitment_filtered) < 15:
            commitment_filtered = genre_filtered.copy()
    elif bq2 == "Series":
        commitment_filtered = genre_filtered[genre_filtered["is_series"] == True].copy()
        if len(commitment_filtered) < 15:
            commitment_filtered = genre_filtered.copy()
    else:
        commitment_filtered = genre_filtered.copy()

    query_text = f"{bq1} {' '.join(target_keywords)}"
    cand_matrix = book_tfidf.transform(commitment_filtered["tags"])
    query_vector = book_tfidf.transform([query_text])

    k_search = min(len(commitment_filtered), 60)
    local_knn = NearestNeighbors(n_neighbors=k_search, metric="cosine", algorithm="brute")
    local_knn.fit(cand_matrix)

    distances, indices = local_knn.kneighbors(query_vector)
    ranked_pool = commitment_filtered.iloc[indices[0]].copy()
    ranked_pool["distance"] = distances[0]

    if bq3 == "Highly Rated":
        ranked_pool["score"] = (ranked_pool["rating"] * 2.5) - (ranked_pool["distance"] * 5.0)
        sorted_results = ranked_pool.sort_values(by=["score", "rating"], ascending=False)
    elif bq3 == "Popular":
        ranked_pool["score"] = np.log1p(ranked_pool["num_ratings_numeric"]) - (ranked_pool["distance"] * 3.0)
        sorted_results = ranked_pool.sort_values(by=["score", "num_ratings_numeric"], ascending=False)
    else:
        gem_pool = ranked_pool[
            (ranked_pool["rating"] >= 4.05) & (ranked_pool["num_ratings_numeric"] <= 75000)
        ]
        if len(gem_pool) >= 6:
            sorted_results = gem_pool.sort_values(by=["rating", "distance"], ascending=[False, True])
        else:
            sorted_results = ranked_pool.sort_values(by=["rating", "distance"], ascending=[False, True])

    recommendations = []
    seen = set()
    for _, row in sorted_results.iterrows():
        key = row["display_title"].lower().strip()
        if key not in seen and len(key) > 1:
            seen.add(key)
            recommendations.append(row)
        if len(recommendations) >= 6:
            break

    if len(recommendations) < 6:
        for _, row in commitment_filtered.sort_values(by="rating", ascending=False).iterrows():
            key = row["display_title"].lower().strip()
            if key not in seen and len(key) > 1:
                seen.add(key)
                recommendations.append(row)
            if len(recommendations) >= 6:
                break

    return pd.DataFrame(recommendations).head(6)

# ============================================================
# HEADER & LANDING SCREEN: CHOOSE MOVIE VS BOOK
# ============================================================

masthead(st.session_state.content_type is None)

if st.session_state.content_type is None:
    columns = st.columns(2, gap="medium")

    with columns[0]:
        if st.button("**🎬 Movies**\nSomething to watch tonight", key="choose_movie", use_container_width=True):
            st.session_state.content_type = "movie"
            st.session_state.movie_step = 1
            st.rerun()

    with columns[1]:
        if st.button("**📖 Books**\nSomething to read next", key="choose_book", use_container_width=True):
            st.session_state.content_type = "book"
            st.session_state.book_step = 1
            st.rerun()

# ============================================================
# MOVIE RECOMMENDATION INTERFACE
# ============================================================

elif st.session_state.content_type == "movie":
    for k, v in [
        ("movie_step", 1),
        ("q1", None),
        ("q2", None),
        ("q3", None),
        ("q4", None),
        ("show_movie_recommendations", False),
    ]:
        if k not in st.session_state:
            st.session_state[k] = v

    if "movie_recommendations" not in st.session_state:
        st.session_state.movie_recommendations = pd.DataFrame()

    MOVIE_ANSWER_KEY = {"region": "q2", "vibe": "q1", "format": "q3", "era": "q4"}
    MOVIE_STEP_LABEL = {"region": "Region", "era": "Era", "vibe": "Vibe", "format": "Series", "picks": "Picks"}

    def movie_flow():
        if st.session_state.q2 == "Desi":
            flow = ["region", "era", "vibe"]
            if st.session_state.q4 in (None, "modern"):
                flow.append("format")
            return flow + ["picks"]
        return ["region", "vibe", "format", "era", "picks"]

    def clear_movie_answers_except(flow, count):
        keep = {MOVIE_ANSWER_KEY[sid] for sid in flow[:count] if sid in MOVIE_ANSWER_KEY}
        for key in MOVIE_ANSWER_KEY.values():
            if key not in keep:
                st.session_state[key] = None
        st.session_state.show_movie_recommendations = False

    def movie_answer(step_id, value):
        st.session_state[MOVIE_ANSWER_KEY[step_id]] = value
        pos = st.session_state.movie_step
        clear_movie_answers_except(movie_flow(), pos)
        st.session_state.movie_step = pos + 1
        st.rerun()

    def choice_grid(options, key_prefix, per_row):
        items = list(options.items())
        for row_start in range(0, len(items), per_row):
            cols = st.columns(per_row, gap="medium")
            for col, (idx, (label, val)) in zip(cols, enumerate(items[row_start : row_start + per_row], start=row_start)):
                with col:
                    if st.button(label, key=f"{key_prefix}_{idx}", use_container_width=True):
                        return val
        return None

    if st.button("← Back", key="back_movie_step"):
        pos = st.session_state.movie_step
        if pos <= 1:
            st.session_state.content_type = None
            st.session_state.movie_step = 1
            st.session_state.q1 = st.session_state.q2 = st.session_state.q3 = st.session_state.q4 = None
        else:
            clear_movie_answers_except(movie_flow(), pos - 2)
            st.session_state.movie_step = pos - 1
        st.rerun()

    movie_q1_options = {
        "**🔥 I need adrenaline**": "action adventure crime",
        "**🧠 Mess with my head**": "mystery horror thriller",
        "**💗 Give me the feels**": "romance drama",
        "**😂 I need a good laugh**": "comedy funny laugh humor",
    }

    # "Mix it up" card removed -> clean 2-choice region selection
    movie_q2_options = {
        "**🇮🇳 Give me Desi**": "Desi",
        "**🌎 Take me Global**": "Global",
    }

    movie_q3_options = {
        "**🎬 Just one movie**": "Standalone",
        "**🔥 Give me a whole universe**": "Franchise",
    }

    movie_q4_options = {
        "**🎞 Black & White Classics**\nPre-1960s timeless cinema": "classic",
        "**👑 Golden Era**\n1960s – 1970s iconic cinema": "golden",
        "**📼 Retro Nostalgia**\n1980s – 1990s vintage hits": "retro",
        "**✨ Modern Cinema**\n2000s to present day": "modern",
    }

    desi_q4_options = {
        "**🎞 Black & White Classics**\nPre-1960s timeless cinema": "classic",
        "**👑 Golden Era**\n1960s – 1970s iconic cinema": "golden",
        "**📼 Retro Masala**\n1980s – 1990s vintage hits": "retro",
        "**✨ Modern Hits**\n2000s to modern era": "modern",
    }

    # Expanded Desi vibes with natural comedy & slapstick entertainer keywords
    desi_q1_options = {
        "**💗 Dil Se (Romance & Drama)**": "romance drama musical love song",
        "**🔥 Action & Masala**": "action crime thriller masala revenge",
        "**😂 Comedy & Lighthearted**": "comedy funny laughter humor slapstick entertainer",
        "**🧠 Suspense & Mystery**": "mystery thriller crime suspense noir",
    }

    is_desi = st.session_state.q2 == "Desi"
    era_options, era_prefix = (desi_q4_options, "dq4") if is_desi else (movie_q4_options, "q4")
    vibe_options, vibe_prefix = (desi_q1_options, "dq1") if is_desi else (movie_q1_options, "q1")

    flow = movie_flow()
    st.session_state.movie_step = max(1, min(st.session_state.movie_step, len(flow)))
    step_id = flow[st.session_state.movie_step - 1]
    render_step_tracker([MOVIE_STEP_LABEL[sid] for sid in flow], st.session_state.movie_step)

    if step_id == "region":
        heading("Where are we going?")
        picked = choice_grid(movie_q2_options, "q2", 2)
        if picked is not None:
            movie_answer("region", picked)

    elif step_id == "era":
        heading("Which era are we watching from? ⏳")
        picked = choice_grid(era_options, era_prefix, 2)
        if picked is not None:
            movie_answer("era", picked)

    elif step_id == "vibe":
        heading("So… what’s the vibe?")
        picked = choice_grid(vibe_options, vibe_prefix, 2)
        if picked is not None:
            movie_answer("vibe", picked)

    elif step_id == "format":
        heading("One movie or a whole obsession? 👀")
        picked = choice_grid(movie_q3_options, "q3", 2)
        if picked is not None:
            movie_answer("format", picked)

    elif step_id == "picks":
        heading("That’s everything. Ready for the reveal? 🎬")
        if st.button("Show me movies", key="recommend_movies"):
            st.session_state.movie_recommendations = get_movie_recommendations()
            st.session_state.show_movie_recommendations = True
            st.rerun()

        if st.session_state.get("show_movie_recommendations", False):
            m_recs = st.session_state.get("movie_recommendations", pd.DataFrame())
            heading("Here's your lineup")
            st.markdown(
                recap_html(
                    [
                        pick_label(movie_q2_options, st.session_state.q2),
                        pick_label(desi_q4_options, st.session_state.q4),
                        pick_label(desi_q1_options, st.session_state.q1),
                        pick_label(movie_q3_options, st.session_state.q3),
                    ]
                    if is_desi
                    else [
                        pick_label(movie_q2_options, st.session_state.q2),
                        pick_label(movie_q1_options, st.session_state.q1),
                        pick_label(movie_q3_options, st.session_state.q3),
                        pick_label(movie_q4_options, st.session_state.q4),
                    ]
                ),
                unsafe_allow_html=True,
            )

            if m_recs.empty:
                st.markdown(
                    '<div class="empty"><b>No movie matches those answers.</b><br>Go back and loosen one. A different region or era usually does it.</div>',
                    unsafe_allow_html=True,
                )
            else:
                vibe_text = {
                    "action adventure crime": "⚡ Pure adrenaline",
                    "mystery horror thriller": "🧠 Mess with your head",
                    "romance drama": "💗 Give me the feels",
                    "comedy funny laugh humor": "😂 Chaos, but make it fun",
                    "romance drama musical love song": "💗 Dil se",
                    "action crime thriller masala revenge": "🔥 Action & masala",
                    "comedy funny laughter humor slapstick entertainer": "😂 Light & comedy",
                    "mystery thriller crime suspense noir": "🧠 Suspense & mystery",
                }
                current_vibe = vibe_text.get(st.session_state.q1, "")

                for row_start in range(0, len(m_recs), 3):
                    row_movies = m_recs.iloc[row_start : row_start + 3]
                    cols = st.columns(3, gap="medium")
                    for n, (col, (_, movie)) in enumerate(zip(cols, row_movies.iterrows())):
                        with col:
                            st.markdown(
                                movie_card_html(movie["title"], movie["genres"], current_vibe, str(movie["source"]), movie.get("year_numeric"), row_start + n),
                                unsafe_allow_html=True,
                            )

            if st.button("↺ Start over", key="start_again_movie"):
                st.session_state.content_type = None
                st.session_state.movie_step = 1
                st.session_state.q1 = st.session_state.q2 = st.session_state.q3 = st.session_state.q4 = None
                st.session_state.show_movie_recommendations = False
                st.session_state.movie_recommendations = pd.DataFrame()
                st.rerun()

# ============================================================
# BOOK RECOMMENDATION INTERFACE
# ============================================================

elif st.session_state.content_type == "book":
    for k, v in [
        ("book_step", 1),
        ("bq1", None),
        ("bq2", None),
        ("bq3", None),
        ("show_book_recommendations", False),
    ]:
        if k not in st.session_state:
            st.session_state[k] = v

    if "book_recommendations" not in st.session_state:
        st.session_state.book_recommendations = pd.DataFrame()

    if st.button("← Back", key="back_book_step"):
        if st.session_state.book_step == 1:
            st.session_state.content_type = None
            st.session_state.book_step = 1
            st.session_state.bq1 = st.session_state.bq2 = st.session_state.bq3 = None
        elif st.session_state.book_step == 2:
            st.session_state.book_step = 1
            st.session_state.bq1 = st.session_state.bq2 = st.session_state.bq3 = None
        elif st.session_state.book_step == 3:
            st.session_state.book_step = 2
            st.session_state.bq2 = st.session_state.bq3 = None
        else:
            st.session_state.book_step = 3
            st.session_state.bq3 = None
            st.session_state.show_book_recommendations = False
        st.rerun()

    book_steps = ["Genre", "Commitment", "Taste", "Picks"]

    book_q1_options = {
        "**💘 Romance**": "Romance",
        "**🪄 Fantasy**": "Fantasy",
        "**🕵 Mystery & Thriller**": "Mystery & Thriller",
        "**👻 Horror & Paranormal**": "Horror & Paranormal",
        "**📚 Fiction & Classics**": "Fiction & Classics",
        "**🧠 Nonfiction & Real Life**": "Nonfiction & Real Life",
    }

    book_q2_options = {
        "**📕 One & done**\nStandalone story": "Standalone",
        "**📚 Long haul**\nSeries & sagas": "Series",
        "**🎲 Surprise me**\nNo preference": "Either",
    }

    book_q3_options = {
        "**⭐ Highly rated**\nTop-rated books": "Highly Rated",
        "**🔥 Popular picks**\nReader favourites": "Popular",
        "**💎 Find me a gem**\nHidden gems": "Gem",
    }

    if st.session_state.book_step == 1:
        render_step_tracker(book_steps, 1)
        heading("What are we reading?")
        options = list(book_q1_options.items())
        for row_start in [0, 3]:
            cols = st.columns(3, gap="medium")
            for col, (idx, (label, val)) in zip(cols, enumerate(options[row_start : row_start + 3], start=row_start)):
                with col:
                    if st.button(label, key=f"bq1_{idx}", use_container_width=True):
                        st.session_state.bq1 = val
                        st.session_state.bq2 = st.session_state.bq3 = None
                        st.session_state.show_book_recommendations = False
                        st.session_state.book_step = 2
                        st.rerun()

    elif st.session_state.book_step == 2:
        render_step_tracker(book_steps, 2)
        heading("What's the commitment?")
        cols = st.columns(3, gap="medium")
        for idx, (label, val) in enumerate(book_q2_options.items()):
            with cols[idx]:
                if st.button(label, key=f"bq2_{idx}", use_container_width=True):
                    st.session_state.bq2 = val
                    st.session_state.bq3 = None
                    st.session_state.show_book_recommendations = False
                    st.session_state.book_step = 3
                    st.rerun()

    elif st.session_state.book_step == 3:
        render_step_tracker(book_steps, 3)
        heading("How should we pick?")
        cols = st.columns(3, gap="medium")
        for idx, (label, val) in enumerate(book_q3_options.items()):
            with cols[idx]:
                if st.button(label, key=f"bq3_{idx}", use_container_width=True):
                    st.session_state.bq3 = val
                    st.session_state.show_book_recommendations = False
                    st.session_state.book_step = 4
                    st.rerun()

    elif st.session_state.book_step == 4:
        render_step_tracker(book_steps, 4)
        heading("Ready for your next chapter? 📖")
        if st.button("Show me books", key="recommend_books"):
            st.session_state.book_recommendations = get_book_recommendations()
            st.session_state.show_book_recommendations = True
            st.rerun()

        if st.session_state.get("show_book_recommendations", False):
            book_recs = st.session_state.get("book_recommendations", pd.DataFrame())
            heading("Your next chapter starts here 📖")
            st.markdown(
                recap_html([
                    pick_label(book_q1_options, st.session_state.bq1),
                    pick_label(book_q2_options, st.session_state.bq2),
                    pick_label(book_q3_options, st.session_state.bq3),
                ]),
                unsafe_allow_html=True,
            )

            if book_recs.empty:
                st.markdown(
                    '<div class="empty"><b>No book matches this exact mix.</b><br>Go back and try a different genre or commitment.</div>',
                    unsafe_allow_html=True,
                )
            else:
                for row_start in range(0, len(book_recs), 3):
                    row_books = book_recs.iloc[row_start : row_start + 3]
                    cols = st.columns(3, gap="medium")
                    for n, (col, (_, book)) in enumerate(zip(cols, row_books.iterrows())):
                        with col:
                            st.markdown(
                                book_card_html(
                                    book["display_title"],
                                    book["author"],
                                    book["genres_clean"],
                                    book["rating"],
                                    row_start + n,
                                ),
                                unsafe_allow_html=True,
                            )

            if st.button("↺ Start over", key="start_again_book"):
                st.session_state.content_type = None
                st.session_state.book_step = 1
                st.session_state.bq1 = st.session_state.bq2 = st.session_state.bq3 = None
                st.session_state.show_book_recommendations = False
                st.session_state.book_recommendations = pd.DataFrame()
                st.rerun()
