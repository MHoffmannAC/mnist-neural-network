# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

An interactive Streamlit "ML playground" that teaches machine learning concepts to Data Science beginners using NFL-themed data. It is deployed on Streamlit Community Cloud, where **memory is the main constraint**. The roadmap lives in `todos.md`. The Prophet app links to sibling apps hosted at `*.streamlit.app`.

## Commands

```bash
source .venv/bin/activate          # local virtualenv
pip install -r requirements.txt    # pinned deps (TensorFlow, Prophet, statsmodels, scikit-learn, Streamlit)

streamlit run app.py               # main multi-page playground
streamlit run prophet_app.py       # standalone app containing only Home / Data / Prophet pages

ruff check .                       # lint (config in pyproject.toml: select=ALL, ignores D, ANN, NPY002; scripts/ excluded)
ruff format .
```

There is no test suite. Pages can be smoke-tested headlessly with `streamlit.testing.v1.AppTest` (`PYTHONPATH=.` is required, because AppTest doesn't add the repo root to `sys.path` the way `streamlit run` does). On macOS, TensorFlow deadlocks if pyarrow (loaded by pandas/sklearn) is imported first. `app.py` imports TensorFlow first on macOS, and test scripts must `import tensorflow` before anything else.

Run Streamlit from the repo root: pages load data via relative paths like `./data/NFL_daily_trends.csv` and import shared helpers as `from pages.utils.ml import ...`.

## Architecture

- **Entry points** `app.py` and `prophet_app.py` build navigation with `st.navigation`/`st.Page` and call `enter_page()` before `page.run()`. Adding a page means creating a file in `pages/` and adding one `PageInfo` to `pages/utils/catalog.py`: the catalog (in recommended learning order: Supervised → Unsupervised → Deep Learning → Time Series) drives the sidebar in `app.py`, the homepage learning paths, the Data page's "Used on" links and the "🧭 Where next?" links that `ui.takeaway()` renders under every page (previous/next, related pages, the page's datasets via `data.py?dataset=<key>`). `prophet_app.py` uses its own homepage and data page (`start_prophet.py`, `data_prophet.py`), limited to Prophet content; both data pages render the NFL trends explorer from `pages/utils/trends_explorer.py`.
- **Pages** (`pages/*.py`) are standalone top-level Streamlit scripts, named by topic prefix: `uml-`, `sml-`, `ts-`/`ts_`, `dl-`, plus `start.py` and `data.py`.
- **Shared modules** (`pages/utils/`):
  - `ui.py`: `apply_base_css(accent)`, `metric_card()`, and the beginner components `page_intro()` (👋 Start here), `takeaway()` (🎓 + Where next?), `advanced_mode()` and `preset_buttons()`. Buttons use callbacks (`toggle()`, `set_state()`) instead of `if st.button(): ...; st.rerun()`, which drops the values of widgets drawn later.
  - `catalog.py`: every learning page (title, icon, description, level, datasets, related pages) in learning order; `prophet_app.py` calls `restrict_to()` so links only target its own pages.
  - `dl.py`: see Data sources below.
  - `glossary.py`: plain-language definitions, used via `ui.term("p")` as widget `help=` text.
  - `ts.py`: the single cached NFL trends loader, frequency maps, resampling, MAE/RMSE/MAPE.
  - `ts_models.py`: every forecasting model as a plain function (`*_forecast(train, steps, ...)`), used by the TS pages, CV and the Leaderboard. Keep heavy imports (Prophet, TensorFlow) inside functions.
  - `nfl_schedule.py`: the NFL calendar (draft, season phases, Super Bowls) used for phase labels and Prophet holidays/regressors.
  - `state.py`: `enter_page()` wipes the previous page's `st.session_state` on every page switch (only the keys in `GLOBAL_KEYS` survive), so pages can keep models in session state without leaking memory.
- **Data sources:**
  - `pages/utils/ml.py` — `generate_ml_data(selected_groups, extra_features=False)` synthesizes NFL player stats (Rush/Rec yards per "True Role" such as Outside WR, RB, QB) with a fixed seed; `extra_features=True` adds Carries/Targets/TDs/Games (Games is deliberate noise). `select_roles(key=...)` renders the role multiselect. Also the shared UML/SML helpers: `role_scale()` (fixed colour per role), `split_players()`/`score_cards()`/`classification_report_section()` for honest train/test evaluation, `k_selection_section()`, `k_distance_section()`, `cluster_match_section()`. Used by the `uml-*`, `sml-*` and `dl-perceptron` pages.
  - `data/NFL_daily_trends.csv` — daily Google Trends interest for "NFL" (columns `ds`, `y`, Prophet-style), used by all time-series pages and `data.py`. The CSVs in the repo root are produced by the pytrends scripts in `scripts/` (stitched 269-day chunks with overlap to normalize daily data); those scripts are ad-hoc tooling, not part of the app, and excluded from ruff.
  - `pages/utils/dl.py` — shared DL helpers: cached `load_mnist()` / `load_fashion_mnist()` (float16, int labels, val + live-test split) and `load_flowers()` (`data/flowers_96.npz`: 400 tf_flowers photos at 96×96 plus precomputed MobileNetV2 embeddings, built by `scripts/make_flowers_subset.py`); `digit_canvas()` (`streamlit_drawable_canvas`); the live-training loop (`ensure_model`/`training_buttons`/`run_training`, state keyed by a page prefix such as `nn`, `cnn`, `fa`); `history_charts()` and `evaluation_section()` (confusion matrix + most confident mistakes).
- **Caching/memory rules:**
  - Every `st.cache_data`/`st.cache_resource` must set `max_entries`.
  - Reuse the shared loaders instead of adding per-page copies.
  - Large read-only arrays go into one `cache_resource` entry and are sliced as views. See `load_mnist()` in `pages/utils/dl.py`.
  - Per-user models live in `st.session_state`. Free them when they are replaced (`dl.reset_training()` pattern).
  - Fit SARIMAX via `ts_models.fit_sarima()` (`low_memory=True`; a weekly s=52 fit otherwise uses ~600–800 MB).
  - `ts_prophet.py` caches one fitted model (`max_entries=1`) and calls `gc.collect()`.
- Entry points call `st.set_option("client.showErrorDetails", value=False)`, so exceptions are hidden in the UI; check the terminal for tracebacks.
