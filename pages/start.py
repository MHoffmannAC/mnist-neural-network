import streamlit as st

from pages.utils.ui import apply_base_css

apply_base_css("green")

# (page file, title, one-line description, level)
LEARNING_PATHS = {
    "📈 Time Series: forecasting NFL search interest": [
        (
            "pages/ts-baseline.py",
            "Baseline Models",
            "The simplest forecasts and the bar every model has to beat.",
            "Beginner",
        ),
        (
            "pages/ts-ets.py",
            "Exponential Smoothing",
            "A weighted memory of the past: level, trend and season.",
            "Beginner",
        ),
        (
            "pages/ts-sarima.py",
            "AR, ARIMA, SARIMA",
            "Predict the future from the series' own past values and errors.",
            "Intermediate",
        ),
        (
            "pages/ts_prophet.py",
            "Prophet",
            "Trend + seasonality + NFL events, added up like building blocks.",
            "Intermediate",
        ),
        (
            "pages/ts-ml.py",
            "ML Regression",
            "Turn the series into a feature table and let ML models predict it.",
            "Intermediate",
        ),
        (
            "pages/ts-lstm.py",
            "LSTM",
            "A neural network that reads the series as a sequence.",
            "Advanced",
        ),
        (
            "pages/ts-validation.py",
            "Cross Validation",
            "Test a model on many cut-off dates to see if it's reliably good.",
            "Intermediate",
        ),
        (
            "pages/ts-leaderboard.py",
            "Leaderboard",
            "Every model on the same test: which one really wins?",
            "Beginner",
        ),
    ],
    "🧠 Deep Learning: from one neuron to image recognition": [
        (
            "pages/dl-perceptron.py",
            "Gradient Descent",
            "Train a single neuron step by step and watch it roll downhill.",
            "Beginner",
        ),
        (
            "pages/dl-nn_mnist.py",
            "Neural Network",
            "Train a network live on handwritten digits and look inside its neurons.",
            "Beginner",
        ),
        (
            "pages/dl-cnn.py",
            "Convolutional Neural Network",
            "Filters that slide over the image: fewer weights, better vision.",
            "Intermediate",
        ),
        (
            "pages/dl-fashion.py",
            "Overfitting (Fashion-MNIST)",
            "Make a network memorise on purpose, then cure it.",
            "Intermediate",
        ),
        (
            "pages/dl-transfer.py",
            "Transfer Learning",
            "Reuse a network pretrained on millions of photos to learn flowers from a handful.",
            "Advanced",
        ),
    ],
    "🔍 Unsupervised Learning: finding player roles without labels": [
        (
            "pages/uml-kmeans.py",
            "KMeans",
            "Group players around K cluster centres, step by step.",
            "Beginner",
        ),
        (
            "pages/uml-dbscan.py",
            "DBSCAN",
            "Find clusters by density and spot outliers.",
            "Intermediate",
        ),
        (
            "pages/uml-gmm.py",
            "GMM",
            "Soft clustering with overlapping Gaussian 'clouds'.",
            "Intermediate",
        ),
        (
            "pages/uml-hierarchical.py",
            "Hierarchical Clustering",
            "Merge the closest players step by step and cut the tree into clusters.",
            "Intermediate",
        ),
        (
            "pages/uml-pca.py",
            "PCA",
            "Squeeze 7 stats per player into a 2D map that keeps most of the information.",
            "Intermediate",
        ),
    ],
    "🎯 Supervised Learning: predicting player stats and roles": [
        (
            "pages/sml-linreg.py",
            "Linear Regression",
            "Fit a straight line by hand, then let least squares beat you.",
            "Beginner",
        ),
        (
            "pages/sml-knn.py",
            "K-Nearest Neighbours",
            "Classify a player by asking the most similar players, and see why scaling matters.",
            "Beginner",
        ),
        (
            "pages/sml-tree.py",
            "Decision Tree",
            "Learn yes/no questions that split the players.",
            "Beginner",
        ),
        (
            "pages/sml-log_reg.py",
            "Logistic Regression",
            "Draw straight decision boundaries with probabilities.",
            "Beginner",
        ),
        (
            "pages/sml-svm.py",
            "SVM",
            "Find the widest margin between groups, even curved ones.",
            "Intermediate",
        ),
        (
            "pages/sml-forest.py",
            "Random Forest & Boosting",
            "From one fragile tree to a forest that votes.",
            "Intermediate",
        ),
    ],
}

LEVEL_BADGES = {
    "Beginner": "🟢 Beginner",
    "Intermediate": "🟡 Intermediate",
    "Advanced": "🔴 Advanced",
}

st.header("Welcome to the Machine Learning Playground")
st.write(
    "Learn machine learning by playing with it. Every page lets you change a model's "
    "settings and immediately see what happens, using NFL-themed data.",
)

st.subheader("How to use a page")
c1, c2, c3 = st.columns(3)
c1.info(
    "**1. Read the 👋 Start here box** at the top: what the model does and what "
    "to try.",
)
c2.info(
    "**2. Play with the sidebar.** Hover over the ❔ icons for plain-language "
    "explanations.",
)
c3.info("**3. Check the 🎓 Key takeaway** at the bottom of the page.")

st.subheader("Learning paths")
st.page_link(
    "pages/data.py",
    label="**Start here: Data Sets.** Get to know the data before modelling it.",
    icon=":material/description:",
)
st.caption("Within each path, work from top to bottom.")

for path_title, pages in LEARNING_PATHS.items():
    with st.expander(path_title, expanded=True):
        for page_file, title, description, level in pages:
            link_col, level_col = st.columns([5, 1])
            with link_col:
                st.page_link(page_file, label=f"**{title}**: {description}")
            level_col.caption(LEVEL_BADGES[level])

st.warning("""If you enjoy the mix of NFL and Data Science, consider checking out my other pages:\n
- [NFL Gameday Analyzer](https://nfl-gameday.streamlit.app/): a bunch of Data Science approaches based on NFL data, including models to predict game outcomes or the next play type and you can even let an AI guess which logo you are drawing. It's a fun way to see Data Science in action with NFL data!\n
- [NFL DataScience Challenges](https://nfl-ds-challenges.streamlit.app/): a collection of Data Science challenges based on NFL data, including datasets and problems to solve. It's a great way to practice your Data Science skills with real-world NFL data!
         """)
