"""Every learning page in one place: sidebar, homepage, Data page and page links.

The order of SECTIONS and of the pages inside them is the recommended learning
order. `app.py` builds the navigation from it, `start.py` the learning paths,
`data.py` its "Used on" links, and `next_steps()` the links under each takeaway.
Adding a page = creating the file and adding one `PageInfo` here.
"""

from typing import NamedTuple

import streamlit as st

DATA_PAGE = "pages/data.py"
LEVEL_BADGES = {
    "Beginner": "🟢 Beginner",
    "Intermediate": "🟡 Intermediate",
    "Advanced": "🔴 Advanced",
}
# Dataset keys used by the Data page (?dataset=<key>)
DATASET_LABELS = {
    "trends": "NFL search interest",
    "players": "Synthetic player stats",
    "mnist": "MNIST digits",
    "fashion": "Fashion-MNIST",
    "flowers": "Flower photos",
}


class PageInfo(NamedTuple):
    file: str
    title: str
    icon: str
    description: str
    level: str
    datasets: tuple[str, ...]
    related: tuple[str, ...] = ()  # files of pages worth visiting from here


class Section(NamedTuple):
    nav_title: str  # sidebar group
    heading: str  # homepage learning path
    pages: tuple[PageInfo, ...]


SECTIONS = (
    Section(
        "Supervised Learning",
        "🎯 Supervised Learning: predicting player stats and roles",
        (
            PageInfo(
                "pages/sml-linreg.py",
                "Linear Regression",
                ":material/trending_up:",
                "Fit a straight line by hand, then let least squares beat you.",
                "Beginner",
                ("players",),
                ("pages/sml-log_reg.py", "pages/ts-ml.py"),
            ),
            PageInfo(
                "pages/sml-knn.py",
                "K-Nearest Neighbours",
                ":material/hub:",
                "Classify a player by asking the most similar players, and see why "
                "scaling matters.",
                "Beginner",
                ("players",),
                ("pages/sml-svm.py", "pages/uml-kmeans.py"),
            ),
            PageInfo(
                "pages/sml-tree.py",
                "Decision Tree",
                ":material/call_split:",
                "Learn yes/no questions that split the players.",
                "Beginner",
                ("players",),
                ("pages/sml-forest.py",),
            ),
            PageInfo(
                "pages/sml-log_reg.py",
                "Logistic Regression",
                ":material/show_chart:",
                "Draw straight decision boundaries with probabilities.",
                "Beginner",
                ("players",),
                ("pages/dl-perceptron.py", "pages/sml-svm.py"),
            ),
            PageInfo(
                "pages/sml-svm.py",
                "SVM",
                ":material/straighten:",
                "Find the widest margin between groups, even curved ones.",
                "Intermediate",
                ("players",),
                ("pages/sml-knn.py", "pages/sml-log_reg.py"),
            ),
            PageInfo(
                "pages/sml-forest.py",
                "Random Forest & Boosting",
                ":material/forest:",
                "From one fragile tree to a forest that votes.",
                "Intermediate",
                ("players",),
                ("pages/sml-tree.py", "pages/ts-ml.py"),
            ),
        ),
    ),
    Section(
        "Unsupervised Learning",
        "🔍 Unsupervised Learning: finding player roles without labels",
        (
            PageInfo(
                "pages/uml-kmeans.py",
                "K-Means",
                ":material/scatter_plot:",
                "Group players around K cluster centres, step by step.",
                "Beginner",
                ("players",),
                ("pages/uml-gmm.py", "pages/uml-dbscan.py", "pages/uml-pca.py"),
            ),
            PageInfo(
                "pages/uml-dbscan.py",
                "DBSCAN",
                ":material/blur_on:",
                "Find clusters by density and spot outliers.",
                "Intermediate",
                ("players",),
                ("pages/uml-kmeans.py", "pages/uml-hierarchical.py"),
            ),
            PageInfo(
                "pages/uml-gmm.py",
                "GMM",
                ":material/bubble_chart:",
                "Soft clustering with overlapping Gaussian 'clouds'.",
                "Intermediate",
                ("players",),
                ("pages/uml-kmeans.py", "pages/uml-dbscan.py"),
            ),
            PageInfo(
                "pages/uml-hierarchical.py",
                "Hierarchical Clustering",
                ":material/account_tree:",
                "Merge the closest players step by step and cut the tree into clusters.",
                "Intermediate",
                ("players",),
                ("pages/uml-kmeans.py", "pages/uml-dbscan.py"),
            ),
            PageInfo(
                "pages/uml-pca.py",
                "PCA",
                ":material/compress:",
                "Squeeze 7 stats per player into a 2D map that keeps most of the "
                "information.",
                "Intermediate",
                ("players",),
                ("pages/uml-kmeans.py", "pages/uml-hierarchical.py"),
            ),
        ),
    ),
    Section(
        "Deep Learning",
        "🧠 Deep Learning: from one neuron to image recognition",
        (
            PageInfo(
                "pages/dl-perceptron.py",
                "Gradient Descent",
                ":material/trending_down:",
                "Train a single neuron step by step and watch it roll downhill.",
                "Beginner",
                ("players",),
                ("pages/sml-log_reg.py",),
            ),
            PageInfo(
                "pages/dl-nn_mnist.py",
                "Neural Network",
                ":material/memory:",
                "Train a network live on handwritten digits and look inside its "
                "neurons.",
                "Beginner",
                ("mnist",),
                ("pages/dl-fashion.py", "pages/ts-lstm.py"),
            ),
            PageInfo(
                "pages/dl-cnn.py",
                "Convolutional Neural Network",
                ":material/image:",
                "Filters that slide over the image: fewer weights, better vision.",
                "Intermediate",
                ("mnist",),
                ("pages/dl-nn_mnist.py", "pages/dl-transfer.py"),
            ),
            PageInfo(
                "pages/dl-fashion.py",
                "Overfitting (Fashion-MNIST)",
                ":material/checkroom:",
                "Make a network memorise on purpose, then cure it.",
                "Intermediate",
                ("fashion", "mnist"),
                ("pages/sml-tree.py", "pages/dl-cnn.py"),
            ),
            PageInfo(
                "pages/dl-transfer.py",
                "Transfer Learning",
                ":material/eco:",
                "Reuse a network pretrained on millions of photos to learn flowers "
                "from a handful.",
                "Advanced",
                ("flowers",),
                ("pages/dl-cnn.py", "pages/dl-fashion.py"),
            ),
        ),
    ),
    Section(
        "Time Series",
        "📈 Time Series: forecasting NFL search interest",
        (
            PageInfo(
                "pages/ts-baseline.py",
                "Baseline Models",
                ":material/trending_flat:",
                "The simplest forecasts and the bar every model has to beat.",
                "Beginner",
                ("trends",),
                ("pages/ts-leaderboard.py",),
            ),
            PageInfo(
                "pages/ts-ets.py",
                "Exponential Smoothing",
                ":material/waves:",
                "A weighted memory of the past: level, trend and season.",
                "Beginner",
                ("trends",),
                ("pages/ts-baseline.py", "pages/ts-leaderboard.py"),
            ),
            PageInfo(
                "pages/ts-sarima.py",
                "AR, ARIMA, SARIMA",
                ":material/query_stats:",
                "Predict the future from the series' own past values and errors.",
                "Intermediate",
                ("trends",),
                ("pages/ts-baseline.py", "pages/ts-leaderboard.py"),
            ),
            PageInfo(
                "pages/ts_prophet.py",
                "Prophet",
                ":material/auto_awesome:",
                "Trend + seasonality + NFL events, added up like building blocks.",
                "Intermediate",
                ("trends",),
                ("pages/ts-baseline.py", "pages/ts-leaderboard.py"),
            ),
            PageInfo(
                "pages/ts-ml.py",
                "ML Regression",
                ":material/smart_toy:",
                "Turn the series into a feature table and let ML models predict it.",
                "Intermediate",
                ("trends",),
                ("pages/sml-forest.py", "pages/ts-leaderboard.py"),
            ),
            PageInfo(
                "pages/ts-lstm.py",
                "LSTM",
                ":material/repeat:",
                "A neural network that reads the series as a sequence.",
                "Advanced",
                ("trends",),
                ("pages/dl-nn_mnist.py", "pages/ts-leaderboard.py"),
            ),
            PageInfo(
                "pages/ts-leaderboard.py",
                "Leaderboard",
                ":material/leaderboard:",
                "Every model on the same test: which one really wins?",
                "Beginner",
                ("trends",),
                ("pages/ts-baseline.py",),
            ),
            PageInfo(
                "pages/ts-validation.py",
                "Cross Validation",
                ":material/fact_check:",
                "Test a model on many cut-off dates to see if it's reliably good.",
                "Intermediate",
                ("trends",),
                ("pages/ts-baseline.py", "pages/ts-leaderboard.py"),
            ),
        ),
    ),
)

ALL_PAGES = [p for section in SECTIONS for p in section.pages]
BY_FILE = {p.file: p for p in ALL_PAGES}
BY_TITLE = {p.title: p for p in ALL_PAGES}
SECTION_OF = {p.file: s for s in SECTIONS for p in s.pages}

# Entry points that only register some pages (prophet_app.py) restrict the links
# to those, because st.page_link fails for pages missing from the navigation.
_available: set[str] | None = None


def restrict_to(files) -> None:
    global _available  # noqa: PLW0603 (one entry point per process)
    _available = set(files)


def is_available(file: str) -> bool:
    return _available is None or file in _available


def pages_using(dataset: str) -> list[PageInfo]:
    return [p for p in ALL_PAGES if dataset in p.datasets]


def data_link(dataset: str, container=st) -> None:
    """Link to the Data page with this dataset preselected."""
    if is_available(DATA_PAGE):
        container.page_link(
            DATA_PAGE,
            label=f"The data: {DATASET_LABELS[dataset]}",
            icon=":material/description:",
            query_params={"dataset": dataset},
        )


def _current_page() -> PageInfo | None:
    from pages.utils.state import ACTIVE_PAGE_KEY  # noqa: PLC0415 (import cycle)

    return BY_TITLE.get(st.session_state.get(ACTIVE_PAGE_KEY))


def next_steps() -> None:
    """'Where next?' links: previous/next page in the learning order, related pages
    and the page's datasets. Rendered under the takeaway on every learning page."""
    page = _current_page()
    if page is None:
        return
    idx = ALL_PAGES.index(page)
    prev_page = ALL_PAGES[idx - 1] if idx > 0 else None
    next_page = ALL_PAGES[idx + 1] if idx + 1 < len(ALL_PAGES) else None
    section = SECTION_OF[page.file]

    def label(p: PageInfo, *, arrow_left: bool) -> str:
        other = SECTION_OF[p.file]
        name = p.title if other is section else f"{p.title} ({other.nav_title})"
        return f"← Previous: {name}" if arrow_left else f"Next: {name} →"

    neighbours = [
        (col, p, left)
        for col, p, left in ((0, prev_page, True), (1, next_page, False))
        if p is not None and is_available(p.file)
    ]
    shown = {p.file for _, p, _ in neighbours}
    related = [BY_FILE[f] for f in page.related if is_available(f) and f not in shown]
    datasets = list(page.datasets) if is_available(DATA_PAGE) else []
    if not (neighbours or related or datasets):
        return

    st.markdown("#### 🧭 Where next?")
    cols = st.columns(2)
    for col, p, left in neighbours:
        cols[col].page_link(p.file, label=label(p, arrow_left=left), icon=p.icon)
    if related or datasets:
        st.caption("Related pages and the data behind this one:")
        cols = st.columns(len(related) + len(datasets))
        for col, p in zip(cols, related, strict=False):
            col.page_link(p.file, label=p.title, icon=p.icon)
        for col, dataset in zip(cols[len(related) :], datasets, strict=True):
            data_link(dataset, col)
