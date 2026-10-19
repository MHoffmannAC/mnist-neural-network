"""Shared deep-learning helpers: image datasets, the digit canvas, live training, evaluation.

TensorFlow is imported inside functions so that importing this module stays cheap.
Every page that trains a model keeps it in session state under its own key prefix
(e.g. "nn", "cnn"); `enter_page()` clears those keys on a page switch.
"""

import gc
import time
from typing import NamedTuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from pages.utils.ml import confusion_matrix_chart
from pages.utils.ui import term

DIGIT_CLASSES = [str(i) for i in range(10)]
FASHION_CLASSES = [
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
VAL_EXAMPLES = 5000  # first half of the test set; the second half is for live testing


class ImageData(NamedTuple):
    """Read-only image arrays, shape (n, 28, 28, 1), scaled to [0, 1], int labels."""

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_live: np.ndarray
    y_live: np.ndarray


def _prepare(train, test, max_train=None) -> ImageData:
    """Shuffle once, scale to [0, 1] and split the test set into val / live test.

    Images are stored as float16 (half the memory of float32; Keras casts each batch
    to float32). The training set is shuffled once, so every training-size subset is
    a cheap view (no copy) of the first rows.
    """
    (x_train, y_train), (x_test, y_test) = train, test
    order = np.random.default_rng(42).permutation(len(x_train))[:max_train]

    def scale(x):
        out = x.reshape(-1, 28, 28, 1).astype("float16")
        out /= 255.0
        return out

    x_test = scale(x_test)
    y_test = y_test.astype("int32")
    data = ImageData(
        scale(x_train[order]),
        y_train[order].astype("int32"),
        x_test[:VAL_EXAMPLES],
        y_test[:VAL_EXAMPLES],
        x_test[VAL_EXAMPLES:],
        y_test[VAL_EXAMPLES:],
    )
    for arr in data:
        arr.setflags(write=False)
    return data


# One shared, read-only copy per dataset for all sessions and pages.
@st.cache_resource(max_entries=1, show_spinner="Loading MNIST...")
def load_mnist() -> ImageData:
    import tensorflow as tf  # noqa: PLC0415

    return _prepare(*tf.keras.datasets.mnist.load_data())


def mnist_subset(max_train: int) -> ImageData:
    """Uncached MNIST with only the first `max_train` training images (the same ones
    as in `load_mnist()`), for one-off use without keeping the full dataset in RAM."""
    import tensorflow as tf  # noqa: PLC0415

    return _prepare(*tf.keras.datasets.mnist.load_data(), max_train=max_train)


@st.cache_resource(max_entries=1, show_spinner="Loading Fashion-MNIST...")
def load_fashion_mnist() -> ImageData:
    import tensorflow as tf  # noqa: PLC0415

    # The Fashion page deliberately trains on small subsets, so 10k images suffice
    return _prepare(*tf.keras.datasets.fashion_mnist.load_data(), max_train=10_000)


FLOWERS_PATH = "./data/flowers_96.npz"
SCRATCH_SIZE = 48  # the from-scratch CNN sees downscaled photos to train in seconds


# The MobileNetV2 embeddings of all 400 photos are precomputed offline by
# scripts/make_flowers_subset.py, so training the head never runs the backbone.
# The backbone itself (~2 MB weights, ~30 MB RAM) is only loaded if a student
# uploads their own photo.
@st.cache_resource(max_entries=1, show_spinner="Loading flower photos...")
def load_flowers():
    import tensorflow as tf  # noqa: PLC0415

    d = np.load(FLOWERS_PATH)
    images, labels = d["images"], d["labels"].astype("int32")
    small = tf.image.resize(images, (SCRATCH_SIZE, SCRATCH_SIZE)).numpy() / 255.0

    def pca_2d(x):
        # Via the small n x n Gram matrix: a full SVD of the 27,648 pixel columns
        # would need ~200 MB of scratch memory.
        x = x.reshape(len(x), -1).astype("float32")
        x -= x.mean(axis=0)
        eigvals, eigvecs = np.linalg.eigh(x @ x.T)
        top = eigvals.argsort()[::-1][:2]
        return eigvecs[:, top] * np.sqrt(np.maximum(eigvals[top], 0))

    embeddings = d["embeddings"].astype("float32")
    data = {
        "images": images,
        "labels": labels,
        "classes": [str(c).capitalize() for c in d["classes"]],
        "embeddings": embeddings,
        "small": small.astype("float32"),
        "pca_pixels": pca_2d(images),
        "pca_embeddings": pca_2d(embeddings),
    }
    for value in data.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return data


# --- Drawing a digit ---
def preprocess_drawing(rgba: np.ndarray) -> np.ndarray | None:
    """Canvas RGBA image -> (28, 28) float32 in [0, 1], MNIST style (20x20 core).

    Returns None if nothing has been drawn yet.
    """
    gray = np.mean(rgba[:, :, :3], axis=2).astype(np.uint8)
    if not gray.any():
        return None
    resized = (
        np.asarray(
            Image.fromarray(gray).resize((20, 20), Image.Resampling.LANCZOS),
        ).astype("float32")
        / 255.0
    )
    img = np.zeros((28, 28), dtype=np.float32)
    img[4:24, 4:24] = np.clip(resized, 0, 1)
    return img


def digit_canvas(key: str = "canvas", size: int = 140) -> np.ndarray | None:
    """Drawing canvas plus a preview of the 28x28 model input. Returns (28, 28) or None."""
    from streamlit_drawable_canvas import st_canvas  # noqa: PLC0415

    st.caption("Draw a digit (0-9). The whole box is scaled to the 20x20 digit area.")
    draw_col, input_col = st.columns([1.1, 0.9])
    with draw_col:
        result = st_canvas(
            fill_color="black",
            stroke_width=15,
            stroke_color="white",
            background_color="black",
            update_streamlit=True,
            height=size,
            width=size,
            drawing_mode="freedraw",
            key=key,
        )
    if result.image_data is None:
        return None
    img = preprocess_drawing(result.image_data)
    if img is not None:
        with input_col:
            st.caption("Model input (28x28):")
            st.image(img, width=100, clamp=True)
    return img


def shift_image(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Move a (28, 28) image by (dx, dy) pixels, filling the gap with black."""
    out = np.zeros_like(img)
    h, w = img.shape
    src = img[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
    out[
        max(0, dy) : max(0, dy) + src.shape[0], max(0, dx) : max(0, dx) + src.shape[1]
    ] = src
    return out


def as_display(img: np.ndarray) -> np.ndarray:
    """(28, 28[, 1]) image of any float dtype -> float32 (28, 28) for st.image."""
    return np.asarray(img, dtype=np.float32).reshape(img.shape[0], img.shape[1])


# --- Live training (one model per page, kept in session state) ---
def _key(prefix: str, name: str) -> str:
    return f"{prefix}_{name}"


def empty_history() -> dict[str, list[float]]:
    return {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}


def reset_training(prefix: str, build_fn) -> None:
    """Replace the page's model (freeing the old one) and clear its training history."""
    for name in ("model", "best_weights", "eval", "extractor"):
        st.session_state.pop(_key(prefix, name), None)
    gc.collect()
    st.session_state[_key(prefix, "model")] = build_fn()
    st.session_state[_key(prefix, "epoch")] = 0
    st.session_state[_key(prefix, "history")] = empty_history()
    st.session_state[_key(prefix, "training")] = False
    st.session_state[_key(prefix, "stopped_early")] = False
    st.session_state[_key(prefix, "run")] = st.session_state.get(_key(prefix, "run"), 0) + 1


def ensure_model(prefix: str, config: dict, build_fn) -> None:
    """(Re)build the model whenever the architecture/training config changes."""
    if st.session_state.get(_key(prefix, "config")) != config:
        st.session_state[_key(prefix, "config")] = config
        reset_training(prefix, build_fn)


def model_of(prefix: str):
    return st.session_state.get(_key(prefix, "model"))


def history_of(prefix: str) -> dict[str, list[float]]:
    return st.session_state.get(_key(prefix, "history"), empty_history())


def epoch_of(prefix: str) -> int:
    return st.session_state.get(_key(prefix, "epoch"), 0)


def model_version(prefix: str) -> tuple[int, int]:
    """(run, epoch): changes with every training step and every reset. Use it as
    the key for results the page caches about its model."""
    return st.session_state.get(_key(prefix, "run"), 0), epoch_of(prefix)


def is_training(prefix: str) -> bool:
    return st.session_state.get(_key(prefix, "training"), False)


def training_buttons(prefix: str, max_epochs: int, build_fn) -> None:
    """Train/Pause and Reset buttons (place inside the sidebar).

    Callbacks run before the script, so the click needs no st.rerun(). An early
    rerun (before the page's later widgets are drawn) can drop those widgets' values.
    """

    def toggle():
        if epoch_of(prefix) < max_epochs:
            st.session_state[_key(prefix, "training")] = not is_training(prefix)
            st.session_state[_key(prefix, "stopped_early")] = False

    c1, c2 = st.columns(2)
    c1.button(
        "⏸ Pause" if is_training(prefix) else "Train / Resume",
        key=f"{prefix}_train_btn",
        on_click=toggle,
    )
    c2.button(
        "Reset Model",
        key=f"{prefix}_reset_btn",
        on_click=reset_training,
        args=(prefix, build_fn),
    )


def training_status(prefix: str, max_epochs: int) -> None:
    status = "🟢 Training..." if is_training(prefix) else "🟡 Paused / Idle"
    if st.session_state.get(_key(prefix, "stopped_early")):
        status = "⏹ Stopped early (validation loss stopped improving)"
    st.markdown(f"**Epoch:** `{epoch_of(prefix)} / {max_epochs}` | Status: {status}")


def run_training(  # noqa: PLR0913
    prefix: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    validation_data: tuple[np.ndarray, np.ndarray],
    max_epochs: int,
    epochs_per_update: int = 1,
    batch_size: int = 128,
    patience: int | None = None,
    x_transform=None,
) -> None:
    """Train a few epochs, record the history, then rerun so the page redraws.

    Call this at the very end of the page. `patience` enables early stopping: training
    halts once the validation loss hasn't improved for that many epochs, and the best
    weights are restored. `x_transform` (e.g. data augmentation) is applied to the
    training images before each chunk of epochs. The best epoch's weights are always
    kept (also mid-chunk and while early stopping is off), so switching early
    stopping on later still restores them.
    """
    if not is_training(prefix):
        return
    epoch = epoch_of(prefix)
    if epoch >= max_epochs:
        st.session_state[_key(prefix, "training")] = False
        st.rerun()

    import tensorflow as tf  # noqa: PLC0415

    model = model_of(prefix)
    target = min(epoch + epochs_per_update, max_epochs)
    x_fit = x_transform(x_train) if x_transform else x_train
    best_key = _key(prefix, "best_weights")

    class KeepBest(tf.keras.callbacks.Callback):
        """Copy the weights after every epoch that sets a new best validation loss."""

        def on_epoch_end(self, _epoch, logs=None):
            val_loss = (logs or {}).get("val_loss")
            best = st.session_state.get(best_key)
            if val_loss is not None and (best is None or val_loss < best[0]):
                st.session_state[best_key] = (val_loss, self.model.get_weights())

    # Tiny models train faster on the CPU than on the Apple GPU (MPS)
    with tf.device("/CPU:0"):
        hist = model.fit(
            x_fit,
            y_train,
            epochs=target,
            initial_epoch=epoch,
            validation_data=validation_data,
            batch_size=batch_size,
            verbose=0,
            callbacks=[KeepBest()],
        )
    del x_fit
    history = history_of(prefix)
    for name in history:
        history[name].extend(hist.history.get(name, []))
    st.session_state[_key(prefix, "epoch")] = target
    st.session_state.pop(_key(prefix, "eval"), None)

    if patience is not None:
        val_loss = history["val_loss"]
        if len(val_loss) - 1 - int(np.argmin(val_loss)) >= patience:
            model.set_weights(st.session_state[best_key][1])
            st.session_state[_key(prefix, "training")] = False
            st.session_state[_key(prefix, "stopped_early")] = True

    if target >= max_epochs:
        st.session_state[_key(prefix, "training")] = False
    time.sleep(0.05)  # lets the browser render before the next chunk
    st.rerun()


# --- Evaluation & charts ---
def history_charts(
    history: dict[str, list[float]], color_train: str = "#60a5fa", height: int = 220
) -> None:
    """Train vs. validation loss and accuracy, side by side."""
    if not history["loss"]:
        st.caption("Press **Train / Resume** to start tracking metrics.")
        return
    epochs = np.arange(1, len(history["loss"]) + 1)
    rows = []
    for metric, title in (("loss", "Loss"), ("accuracy", "Accuracy")):
        for split, prefix in (("Train", ""), ("Validation", "val_")):
            values = history.get(prefix + metric, [])
            rows.extend(
                {"Epoch": e, "Value": v, "Split": split, "Metric": title}
                for e, v in zip(epochs, values, strict=False)
            )
    df = pd.DataFrame(rows)
    color = alt.Color(
        "Split:N",
        scale=alt.Scale(domain=["Train", "Validation"], range=[color_train, "#f472b6"]),
        legend=alt.Legend(orient="top", title=None),
    )
    c1, c2 = st.columns(2)
    for col, metric, y_scale, fmt in (
        (c1, "Loss", alt.Scale(type="log"), ".3f"),
        (c2, "Accuracy", alt.Scale(zero=False), ".1%"),
    ):
        chart = (
            alt.Chart(df[df["Metric"] == metric])
            .mark_line(point=len(epochs) <= 30)
            .encode(
                x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y(
                    "Value:Q", title=metric, scale=y_scale, axis=alt.Axis(format=fmt)
                ),
                color=color,
                tooltip=["Epoch", "Split", alt.Tooltip("Value:Q", format=fmt)],
            )
            .properties(height=height, title=f"{metric}: train vs. validation")
        )
        col.altair_chart(chart, width="stretch")

    gap = history["accuracy"][-1] - history["val_accuracy"][-1]
    best_val = int(np.argmin(history["val_loss"]))
    if gap > 0.05 and best_val < len(epochs) - 3:  # noqa: PLR2004
        st.warning(
            f"📉 **Overfitting:** training accuracy is {gap:.0%} higher than validation "
            f"accuracy, and the validation loss has been rising since epoch "
            f"{best_val + 1}. The network is memorising the training images.",
        )


def predict_probs(prefix: str, x: np.ndarray) -> np.ndarray:
    """Class probabilities for x, cached until the model trains further."""
    cached = st.session_state.get(_key(prefix, "eval"))
    if cached is not None and cached[0] is x:
        return cached[1]
    import tensorflow as tf  # noqa: PLC0415

    with tf.device("/CPU:0"):
        probs = model_of(prefix).predict(x, batch_size=500, verbose=0)
    st.session_state[_key(prefix, "eval")] = (x, probs)
    return probs


def evaluation_section(
    prefix: str,
    x_val: np.ndarray,
    y_val: np.ndarray,
    labels: list[str],
    n_mistakes: int = 8,
) -> None:
    """Confusion matrix and the most confident mistakes on the validation set."""
    if not history_of(prefix)["loss"] or is_training(prefix):
        st.caption("Train the model (and pause it) to see where it goes wrong.")
        return
    probs = predict_probs(prefix, x_val)
    y_pred = probs.argmax(axis=1)
    acc = float(np.mean(y_pred == y_val))

    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.markdown(
            f"**Confusion matrix** ({len(y_val):,} validation images, {acc:.1%} correct)",
            help=term("confusion_matrix"),
        )
        st.altair_chart(confusion_matrix_chart(y_val, y_pred, labels), width="stretch")
        st.caption(
            "Rows: the true class. Columns: what the model predicted. The green diagonal "
            "holds the correct answers; red cells show which classes get confused.",
        )
    with c2:
        st.markdown("**Most confident mistakes**")
        wrong = np.flatnonzero(y_pred != y_val)
        if len(wrong) == 0:
            st.success("No mistakes on the validation set!")
            return
        worst = wrong[np.argsort(-probs[wrong, y_pred[wrong]])][:n_mistakes]
        cols = st.columns(4)
        for i, idx in enumerate(worst):
            with cols[i % 4]:
                st.image(as_display(x_val[idx]), width=80, clamp=True)
                st.caption(
                    f"True **{labels[y_val[idx]]}**<br>"
                    f"Said {labels[y_pred[idx]]} ({probs[idx, y_pred[idx]]:.0%})",
                    unsafe_allow_html=True,
                )
        st.caption(
            "Images the model got wrong while being very sure. Some are honestly "
            "ambiguous, even for humans.",
        )


def confidence_chart(
    probs: np.ndarray, labels: list[str], height: int = 120
) -> alt.Chart:
    """Bar chart of softmax probabilities, the winner highlighted."""
    winner = int(np.argmax(probs))
    df = pd.DataFrame(
        {
            "Class": labels,
            "Confidence": probs,
            "Color": [
                "#10b981" if i == winner else "#64748b" for i in range(len(labels))
            ],
        },
    )
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Class:N", sort=labels, axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y(
                "Confidence:Q",
                scale=alt.Scale(domain=[0, max(float(probs.max()), 0.1)]),
                axis=alt.Axis(title=None, format=".0%"),
            ),
            color=alt.Color("Color:N", scale=None),
            tooltip=["Class", alt.Tooltip("Confidence", format=".2%")],
        )
        .properties(height=height)
    )
