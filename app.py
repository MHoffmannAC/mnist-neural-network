import sys

if sys.platform == "darwin":
    # On macOS, TensorFlow training deadlocks if pyarrow (loaded by pandas,
    # scikit-learn and statsmodels) was imported first. Importing TensorFlow up
    # front avoids that. Linux (Streamlit Cloud) skips this so it doesn't pay
    # TensorFlow's memory until a deep-learning page is opened.
    import tensorflow  # noqa: F401

import streamlit as st

from pages.utils.state import enter_page


def main() -> None:
    st.set_page_config(layout="wide")
    st.set_option("client.showErrorDetails", value=False)

    page = st.navigation(
        {
            "General Pages": [
                st.Page(
                    "pages/start.py",
                    title="Homepage",
                    icon=":material/house:",
                    default=True,
                ),
                st.Page(
                    "pages/data.py",
                    title="Data Sets",
                    icon=":material/description:",
                ),
            ],
            "Unsupervised Machine Learning": [
                st.Page(
                    "pages/uml-kmeans.py",
                    title="KMeans",
                    icon=":material/home:",
                ),
                st.Page(
                    "pages/uml-dbscan.py",
                    title="DBSCAN",
                    icon=":material/blur_on:",
                ),
                st.Page(
                    "pages/uml-gmm.py",
                    title="GMM",
                    icon=":material/bubble_chart:",
                ),
                st.Page(
                    "pages/uml-hierarchical.py",
                    title="Hierarchical Clustering",
                    icon=":material/account_tree:",
                ),
                st.Page(
                    "pages/uml-pca.py",
                    title="PCA",
                    icon=":material/compress:",
                ),
            ],
            "Supervised Machine Learning": [
                st.Page(
                    "pages/sml-linreg.py",
                    title="Linear Regression",
                    icon=":material/trending_up:",
                ),
                st.Page(
                    "pages/sml-knn.py",
                    title="K-Nearest Neighbours",
                    icon=":material/hub:",
                ),
                st.Page(
                    "pages/sml-tree.py",
                    title="DecisionTree",
                    icon=":material/account_tree:",
                ),
                st.Page(
                    "pages/sml-svm.py",
                    title="SVM",
                    icon=":material/straighten:",
                ),
                st.Page(
                    "pages/sml-log_reg.py",
                    title="LogisticRegression",
                    icon=":material/show_chart:",
                ),
                st.Page(
                    "pages/sml-forest.py",
                    title="Random Forest & Boosting",
                    icon=":material/forest:",
                ),
            ],
            "Time Series": [
                st.Page(
                    "pages/ts-baseline.py",
                    title="Baseline Models",
                    icon=":material/trending_flat:",
                ),
                st.Page(
                    "pages/ts-ets.py",
                    title="Exponential Smoothing",
                    icon=":material/waves:",
                ),
                st.Page(
                    "pages/ts-sarima.py",
                    title="AR, ARIMA, SARIMA",
                    icon=":material/query_stats:",
                ),
                st.Page(
                    "pages/ts_prophet.py",
                    title="Prophet",
                    icon=":material/auto_awesome:",
                ),
                st.Page(
                    "pages/ts-ml.py",
                    title="ML Regression",
                    icon=":material/smart_toy:",
                ),
                st.Page(
                    "pages/ts-lstm.py",
                    title="LSTM",
                    icon=":material/repeat:",
                ),
                st.Page(
                    "pages/ts-validation.py",
                    title="Cross Validation",
                    icon=":material/fact_check:",
                ),
                st.Page(
                    "pages/ts-leaderboard.py",
                    title="Leaderboard",
                    icon=":material/leaderboard:",
                ),
            ],
            "Deep Learning": [
                st.Page(
                    "pages/dl-perceptron.py",
                    title="Gradient Descent",
                    icon=":material/trending_down:",
                ),
                st.Page(
                    "pages/dl-nn_mnist.py",
                    title="Neural Network",
                    icon=":material/memory:",
                ),
                st.Page(
                    "pages/dl-cnn.py",
                    title="Convolutional Neural Network",
                    icon=":material/image:",
                ),
                st.Page(
                    "pages/dl-fashion.py",
                    title="Overfitting (Fashion-MNIST)",
                    icon=":material/checkroom:",
                ),
                st.Page(
                    "pages/dl-transfer.py",
                    title="Transfer Learning",
                    icon=":material/eco:",
                ),
            ],
        },
        expanded=True,
    )

    enter_page(page.title)
    page.run()


if __name__ == "__main__":
    main()
