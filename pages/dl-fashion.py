import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

from pages.utils.dl import (
    FASHION_CLASSES,
    as_display,
    ensure_model,
    evaluation_section,
    history_charts,
    history_of,
    is_training,
    load_fashion_mnist,
    mnist_subset,
    model_of,
    run_training,
    training_buttons,
    training_status,
)
from pages.utils.ui import (
    advanced_mode,
    apply_base_css,
    metric_card,
    page_intro,
    preset_buttons,
    takeaway,
    term,
)

st.set_page_config(layout="wide", page_title="Fashion-MNIST & Overfitting")
apply_base_css("amber")

P = "fa"  # session-state prefix for this page's model and training history
MAX_RUNS = 6  # pinned experiments kept for comparison


def build_model(dropout, l2, lr, hidden=(256, 128)):
    """A dense network that is far too big for a few hundred images: it will overfit."""
    reg = tf.keras.regularizers.l2(l2) if l2 else None
    layers = [tf.keras.Input(shape=(28, 28, 1)), tf.keras.layers.Flatten()]
    for units in hidden:
        layers.append(
            tf.keras.layers.Dense(units, activation="relu", kernel_regularizer=reg)
        )
        if dropout:
            layers.append(tf.keras.layers.Dropout(dropout))
    layers.append(tf.keras.layers.Dense(10, activation="softmax"))
    model = tf.keras.Sequential(layers)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def augment(x):
    """Random 1-pixel shifts and random left-right flips (a fresh copy).

    Stronger shifts (2+ pixels) made validation accuracy worse on 500 images.
    """
    rng = np.random.default_rng()
    out = np.empty_like(x)
    shifts = rng.integers(-1, 2, size=(len(x), 2))
    flips = rng.random(len(x)) < 0.5  # noqa: PLR2004
    for i, (dy, dx) in enumerate(shifts):
        img = np.roll(x[i], (dy, dx), axis=(0, 1))
        out[i] = img[:, ::-1] if flips[i] else img
    return out


@st.cache_data(
    max_entries=1, show_spinner="Training logistic regression on both datasets..."
)
def linear_baselines(n_train=3000, epochs=10):
    """Accuracy of a purely linear model (no hidden layer) on MNIST vs. Fashion-MNIST."""
    results = {}
    for name, data in (
        # Not load_mnist(): its shared cache would keep ~110 MB just for this button
        ("MNIST (digits)", mnist_subset(n_train)),
        ("Fashion-MNIST", load_fashion_mnist()),
    ):
        tf.keras.utils.set_random_seed(0)
        model = build_model(0, 0, 0.001, hidden=())
        with tf.device("/CPU:0"):
            model.fit(
                data.x_train[:n_train],
                data.y_train[:n_train],
                epochs=epochs,
                batch_size=128,
                verbose=0,
            )
            results[name] = model.evaluate(data.x_val, data.y_val, verbose=0)[1]
        del model
    return results


@st.cache_data(max_entries=1, show_spinner=False)
def mnist_samples():
    """One MNIST thumbnail per digit, without keeping MNIST itself in memory."""
    d = mnist_subset(0)
    return sample_grid(d.x_val, d.y_val, [str(i) for i in range(10)])


def sample_grid(x, y, labels, per_class=1):
    """First `per_class` images of every class, with captions."""
    images, captions = [], []
    for c in range(len(labels)):
        for idx in np.flatnonzero(y == c)[:per_class]:
            images.append(as_display(x[idx]))
            captions.append(labels[c])
    return images, captions


# --- Sidebar ---
PRESETS = {
    "😈 Force overfitting": {
        "fa_n": 500,
        "fa_dropout": False,
        "fa_l2": False,
        "fa_aug": False,
        "fa_es": False,
    },
    "💧 + Dropout": {
        "fa_n": 500,
        "fa_dropout": True,
        "fa_l2": False,
        "fa_aug": False,
        "fa_es": False,
    },
    "🪞 + Augmentation": {
        "fa_n": 500,
        "fa_dropout": False,
        "fa_l2": False,
        "fa_aug": True,
        "fa_es": False,
    },
    "📚 More data": {
        "fa_n": 10000,
        "fa_dropout": False,
        "fa_l2": False,
        "fa_aug": False,
        "fa_es": False,
    },
}
for key, default in {
    "fa_n": 500,
    "fa_dropout": False,
    "fa_l2": False,
    "fa_aug": False,
    "fa_es": False,
}.items():
    st.session_state.setdefault(key, default)

with st.sidebar:
    st.title("👕 Overfitting Lab")
    advanced = advanced_mode()
    st.markdown("### Data")
    n_train = st.select_slider(
        "Training images",
        [250, 500, 1000, 3000, 10000],
        key="fa_n",
        help=term("training_size") + " Few images make overfitting easy to see.",
    )
    st.markdown("### Remedies against overfitting")
    use_dropout = st.toggle(
        "Dropout",
        key="fa_dropout",
        help="During training, randomly switch off some of the neurons in every step "
        "(30% by default; Advanced mode lets you change it), so the network can't rely "
        "on a few memorised details.",
    )
    use_l2 = st.toggle(
        "L2 weight penalty",
        key="fa_l2",
        help="Add the size of the weights to the loss. Large weights become expensive, "
        "which keeps the model simpler. (The penalty is part of the loss, so the loss "
        "curves sit higher: compare accuracies instead.)",
    )
    use_aug = st.toggle(
        "Data augmentation",
        key="fa_aug",
        help="Show slightly shifted and mirrored copies of the training images each "
        "epoch, as if we had more data.",
    )
    use_es = st.toggle(
        "Early stopping",
        key="fa_es",
        help="Stop as soon as the validation loss hasn't improved for a few epochs (3 by "
        "default; Advanced mode lets you change this *patience*) and go back to the "
        "best weights.",
    )
    st.caption(
        "Each remedy makes memorising harder. Stack too many and the network can't "
        "even learn the training images any more (*underfitting*).",
    )
    epochs = st.number_input("Max Epochs", 1, 100, 40, help=term("epoch"))
    lr, dropout_rate, l2_strength, patience = 0.001, 0.3, 0.001, 3
    if advanced:
        lr = st.selectbox(
            "Learning Rate", [0.0001, 0.001, 0.01], 1, help=term("learning_rate")
        )
        dropout_rate = st.slider("Dropout rate", 0.1, 0.7, 0.3, 0.1)
        l2_strength = st.select_slider("L2 strength", [0.0001, 0.001, 0.01], 0.001)
        patience = st.slider("Early-stopping patience (epochs)", 1, 10, 3)

    dropout = dropout_rate if use_dropout else 0
    l2 = l2_strength if use_l2 else 0

    def build():
        tf.keras.utils.set_random_seed(0)  # same start for every experiment
        return build_model(dropout, l2, lr)

    config = {"n": n_train, "dropout": dropout, "l2": l2, "aug": use_aug, "lr": lr}
    ensure_model(P, config, build)
    st.markdown("---")
    training_buttons(P, epochs, build)

data = load_fashion_mnist()
history = history_of(P)
labels_on = [
    name
    for name, on in (
        ("Dropout", use_dropout),
        ("L2", use_l2),
        ("Augmentation", use_aug),
        ("Early stop", use_es),
    )
    if on
]
run_label = f"{n_train} imgs" + (
    " + " + ", ".join(labels_on) if labels_on else ", no remedies"
)

# --- Main UI ---
st.title("👕 Fashion-MNIST & Overfitting")
page_intro(
    "Fashion-MNIST has the same format as the handwritten digits (28×28 grey images, "
    "10 classes), but shows clothes, and it is much harder. Here we train a big network "
    "on very few images on purpose, so it **overfits**: it memorises the training "
    "images instead of learning what a shirt looks like. Then we try the standard "
    "remedies.",
    [
        "Press **😈 Force overfitting**, train, and watch the validation loss turn "
        "upwards while the training loss keeps falling.",
        "Click **📌 Keep this run**, then switch on **Dropout** and train again. Compare "
        "the two runs in the chart below.",
        "Try **🪞 + Augmentation** and **📚 More data**: which helps the most? Then "
        "switch on *every* remedy at once. Is more always better?",
    ],
)

with st.expander("🤔 Why is MNIST too easy?", expanded=False):
    g1, g2 = st.columns(2)
    for col, title, (imgs, caps) in (
        (g1, "MNIST", mnist_samples()),
        (g2, "Fashion-MNIST", sample_grid(data.x_val, data.y_val, FASHION_CLASSES)),
    ):
        col.markdown(f"**{title}**")
        col.image(imgs, width=56, caption=caps)
    st.write(
        "Digits differ by a few clear strokes, so even a model without any hidden layer "
        "(plain logistic regression) does well. Shirts, T-shirts, pullovers and coats "
        "share the same silhouette and differ in subtle details.",
    )
    if st.button("Compare a linear model on both datasets"):
        st.session_state.fa_linear = linear_baselines()
    if "fa_linear" in st.session_state:
        cols = st.columns(2)
        for col, (name, acc) in zip(
            cols, st.session_state.fa_linear.items(), strict=True
        ):
            with col:
                metric_card(f"Linear model on {name}", f"{acc:.1%}")
        st.caption(
            "Same model, same 3,000 training images, 10 epochs. Most published MNIST "
            "tricks look great because the dataset is easy; Fashion-MNIST separates "
            "good ideas from lucky ones.",
        )

st.markdown("**Try this:**")
preset_buttons(PRESETS)
st.markdown(
    f"**Model:** 784 → 256 → 128 → 10 ({model_of(P).count_params():,} weights) trained on "
    f"**{n_train:,} images**: that is "
    f"**{model_of(P).count_params() // n_train:,} weights per training image**, plenty of "
    "room to memorise.",
)
training_status(P, epochs)

st.subheader("📊 Train vs. validation")
history_charts(history, color_train="#fbbf24")

# --- Comparing runs ---
runs = st.session_state.setdefault("fa_runs", [])
c_pin, c_clear = st.columns([1, 1])
if c_pin.button(
    "📌 Keep this run for comparison", disabled=not history["loss"] or is_training(P)
):
    runs.append({"label": run_label, **{k: list(v) for k, v in history.items()}})
    del runs[:-MAX_RUNS]
if runs and c_clear.button("🗑️ Clear kept runs"):
    runs.clear()

if runs:
    st.subheader("🧪 Your experiments")
    rows, table = [], []
    for i, run in enumerate(runs, 1):
        name = f"{i}. {run['label']}"
        rows.extend(
            {"Epoch": e, "Validation accuracy": v, "Run": name}
            for e, v in enumerate(run["val_accuracy"], 1)
        )
        table.append(
            {
                "Run": name,
                "Epochs": len(run["loss"]),
                "Train acc": run["accuracy"][-1],
                "Val acc": run["val_accuracy"][-1],
                "Gap": run["accuracy"][-1] - run["val_accuracy"][-1],
                "Best val acc": max(run["val_accuracy"]),
            },
        )
    st.altair_chart(
        alt.Chart(pd.DataFrame(rows))
        .mark_line()
        .encode(
            x="Epoch:Q",
            y=alt.Y(
                "Validation accuracy:Q",
                scale=alt.Scale(zero=False),
                axis=alt.Axis(format=".0%"),
            ),
            color=alt.Color("Run:N", legend=alt.Legend(orient="bottom", columns=2)),
            tooltip=[
                "Run",
                "Epoch",
                alt.Tooltip("Validation accuracy:Q", format=".1%"),
            ],
        )
        .properties(
            height=280, title="Validation accuracy of your kept runs (higher is better)"
        ),
        width="stretch",
    )
    st.dataframe(
        pd.DataFrame(table).style.format(
            {
                "Train acc": "{:.1%}",
                "Val acc": "{:.1%}",
                "Gap": "{:.1%}",
                "Best val acc": "{:.1%}",
            },
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "**Gap** = train accuracy minus validation accuracy. A big gap means "
        "overfitting. A good remedy shrinks the gap *and* keeps the validation accuracy high.",
    )

st.subheader("🔎 Which clothes get confused?")
evaluation_section(P, data.x_val, data.y_val, FASHION_CLASSES)

takeaway(
    "Overfitting shows up as a growing gap between training and validation curves. "
    "The best cure is more data; when that's not possible, dropout, weight penalties, "
    "augmentation (fake extra data) and early stopping all make memorising harder.",
)

run_training(
    P,
    data.x_train[:n_train],
    data.y_train[:n_train],
    (data.x_val, data.y_val),
    max_epochs=epochs,
    batch_size=64,
    patience=patience if use_es else None,
    x_transform=augment if use_aug else None,
)
