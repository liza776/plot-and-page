**Live App:** [plot-and-page-gbft8mw8akcvr3m3fjnf7i.streamlit.app](https://plot-and-page-gbft8mw8akcvr3m3fjnf7i.streamlit.app)
# Plot & Page

An interactive, content-based movie and book recommendation web app built with Python, Scikit-Learn, and Streamlit.

## Features
- **Dual discovery flow:** Switch between **Movies** and **Books** with a guided, multi-step preference picker.
- **Content-based ranking:** Uses **TF-IDF vectorization** and **Nearest Neighbors (cosine similarity)** to match genres, plots, cast/directors, and book descriptions.
- **Blended scoring:** Balances semantic closeness with audience ratings and popularity.
- **Smart filtering:** Supports era ranges (Classics to Modern), standalone vs. franchise/series deduplication, and hidden-gem discovery.
- **Custom dark-mode UI:** Minimal editorial layout inspired by a "Night at the Box Office" theme.

## Tech Stack
- **Language:** Python
- **ML / NLP:** Scikit-Learn (`TfidfVectorizer`, `NearestNeighbors`)
- **Data Handling:** Pandas, NumPy
- **Web App:** Streamlit

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
