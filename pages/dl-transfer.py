import gc
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from pages.utils.dl import SCRATCH_SIZE, confidence_chart, history_charts, load_flowers
from pages.utils.ui import (
    advanced_mode,
    apply_base_css,
    metric_card,
    page_intro,
    preset_buttons,
    takeaway,
    term,
)

st.set_page_config(layout="wide", page_title="Transfer Learning Playground")
apply_base_css("amber")

TRAIN_POOL = 50  # per class; the remaining photos (30 of 80) are the test set
SIZE_OPTIONS = [5, 10, 20, 50]


def split_indices(labels, n_per_class):
    """First n photos per class for training (from the first TRAIN_POOL), the rest for testing."""
    train, test = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        train.append(idx[:n_per_class])
        test.append(idx[TRAIN_POOL:])
    return np.concatenate(train), np.concatenate(test)


def build_head(n_classes, hidden):
    import tensorflow as tf  # noqa: PLC0415

    layers = [tf.keras.Input((1280,)), tf.keras.layers.Dropout(0.2)]
    if hidden:
        layers.append(tf.keras.layers.Dense(64, activation="relu"))
    layers.append(tf.keras.layers.Dense(n_classes, activation="softmax"))
    return tf.keras.Sequential(layers)


def build_scratch_cnn(n_classes):
    import tensorflow as tf  # noqa: PLC0415

    return tf.keras.Sequential(
        [
            tf.keras.Input((SCRATCH_SIZE, SCRATCH_SIZE, 3)),
            tf.keras.layers.Conv2D(16, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(32, 3, activation="relu"),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(n_classes, activation="softmax"),
        ],
    )


def fit(model, x, y, validation_data, epochs, lr):  # noqa: PLR0913
    import tensorflow as tf  # noqa: PLC0415

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    start = time.perf_counter()
    with tf.device("/CPU:0"):
        hist = model.fit(
            x,
            y,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=16,
            verbose=0,
        )
    seconds = time.perf_counter() - start
    probs = model.predict(validation_data[0], verbose=0)
    return {
        "history": {k: list(map(float, v)) for k, v in hist.history.items()},
        "probs": probs,
        "accuracy": float(np.mean(probs.argmax(axis=1) == validation_data[1])),
        "params": model.count_params(),
        "seconds": seconds,
    }


# Training is deterministic, so results are shared between students. Only small
# arrays are cached (histories, test predictions, the head's ~6k weights), never
# Keras models.
@st.cache_data(max_entries=16, show_spinner=False)
def train_both(n_per_class, hidden, head_epochs, scratch_epochs):
    import tensorflow as tf  # noqa: PLC0415

    data = load_flowers()
    y = data["labels"]
    n_classes = len(data["classes"])
    train, test = split_indices(y, n_per_class)

    tf.keras.utils.set_random_seed(0)
    head = build_head(n_classes, hidden)
    head_result = fit(
        head,
        data["embeddings"][train],
        y[train],
        (data["embeddings"][test], y[test]),
        head_epochs,
        1e-3,
    )
    head_result["weights"] = head.get_weights()

    tf.keras.utils.set_random_seed(0)
    cnn = build_scratch_cnn(n_classes)
    scratch_result = fit(
        cnn,
        data["small"][train],
        y[train],
        (data["small"][test], y[test]),
        scratch_epochs,
        3e-3,
    )
    del head, cnn
    gc.collect()
    return head_result, scratch_result


@st.cache_resource(max_entries=1, show_spinner="Loading MobileNetV2 (2 MB)...")
def load_backbone():
    import tensorflow as tf  # noqa: PLC0415

    return tf.keras.applications.MobileNetV2(
        input_shape=(96, 96, 3),
        alpha=0.35,
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )


def center_crop_96(file) -> np.ndarray:
    img = Image.open(file).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    return np.asarray(img.resize((96, 96), Image.Resampling.LANCZOS), dtype=np.uint8)


def show_takeaway():
    takeaway(
        "With little data, don't start from zero: reuse a network pretrained on "
        "millions of images as a frozen feature extractor and only train a small "
        "head. It learns in seconds from a handful of examples, while a network "
        "trained from scratch needs far more data to stop memorising.",
    )


# --- Sidebar ---
with st.sidebar:
    st.title("🌼 Transfer Learning")
    advanced = advanced_mode()

    st.subheader("1. Training Data")
    st.session_state.setdefault("tl_n", 10)  # presets overwrite this key
    n_per_class = st.select_slider(
        "Training photos per flower",
        SIZE_OPTIONS,
        key="tl_n",
        help=term("training_size")
        + f" Both models get exactly the same photos, picked from the first "
        f"{TRAIN_POOL} of each flower; the rest are kept aside for testing.",
    )

    hidden, head_epochs, scratch_epochs = False, 60, 40
    if advanced:
        st.subheader("2. Models")
        hidden = st.checkbox(
            "Hidden layer in the head (64 neurons)",
            key="tl_hidden",
            help=term("hidden_layer"),
        )
        head_epochs = st.slider("Head epochs", 10, 150, 60, 10, help=term("epoch"))
        scratch_epochs = st.slider(
            "From-scratch CNN epochs",
            10,
            100,
            40,
            10,
            help=term("epoch"),
        )

data = load_flowers()
classes = data["classes"]
labels = data["labels"]
n_test = len(split_indices(labels, n_per_class)[1])

# --- Main UI ---
st.title("🌼 Transfer Learning: Reusing a Pretrained Network")
page_intro(
    "Training a vision network from scratch needs thousands of photos. **Transfer "
    "learning** takes a network that was already trained on 1.4 million everyday "
    "photos (ImageNet), so it already knows edges, textures and shapes. We *freeze* "
    "it, use it as a feature extractor, and only train a tiny new **head** on top: "
    "here, to tell 5 kinds of flowers apart from just a few photos each.",
    [
        "Look at *Step 2*: the pretrained features already sort flowers into "
        "groups, before any training on flowers.",
        "Train both models with **5 photos per flower**. Which one is better?",
        "Increase to **50 photos per flower**. Does the from-scratch CNN catch up?",
        "Upload your own flower photo in *Step 5*.",
    ],
)

preset_buttons(
    {
        "🌱 Only 5 photos per flower": {"tl_n": 5},
        "🌳 All 50 photos per flower": {"tl_n": 50},
    },
)

# Step 1: the data
with st.expander("Step 1: The flower photos", expanded=True):
    st.caption(
        f"{len(labels)} photos (96x96 pixels), {len(labels) // len(classes)} per "
        "flower, from the *tf_flowers* dataset (CC BY 2.0).",
    )
    for c, name in enumerate(classes):
        cols = st.columns([1.2] + [1] * 8)
        cols[0].markdown(f"**{name}**")
        for col, idx in zip(cols[1:], np.flatnonzero(labels == c)[:8], strict=False):
            col.image(data["images"][idx], width="stretch")

# Step 2: what the frozen network sees
with st.expander("Step 2: What the pretrained network already knows", expanded=True):
    st.markdown(
        "Each photo is squeezed to 2 numbers (with PCA) so we can plot it. **Left:** "
        "from the raw pixels. **Right:** from the 1,280 features of the frozen "
        "MobileNetV2, which has never been trained on these flowers.",
    )
    pca_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "x": data[key][:, 0],
                    "y": data[key][:, 1],
                    "Flower": [classes[i] for i in labels],
                    "View": view,
                },
            )
            for key, view in (
                ("pca_pixels", "Raw pixels"),
                ("pca_embeddings", "Pretrained features"),
            )
        ],
    )
    c1, c2 = st.columns(2)
    for col, view in zip((c1, c2), ("Raw pixels", "Pretrained features"), strict=True):
        col.altair_chart(
            alt.Chart(pca_df[pca_df["View"] == view])
            .mark_circle(size=40, opacity=0.75)
            .encode(
                x=alt.X("x:Q", axis=None),
                y=alt.Y("y:Q", axis=None),
                color=alt.Color(
                    "Flower:N",
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=["Flower"],
            )
            .properties(height=300, title=view),
            width="stretch",
        )
    st.caption(
        "In raw pixels, the flowers are one big mixed cloud: photos mostly differ in "
        "lighting and background. In the pretrained features, flowers of the same "
        "kind already cluster noticeably, even squeezed to 2 numbers. The head gets "
        "all 1,280 features, which makes its job much easier.",
    )

# Step 3: train both models
st.subheader("Step 3: Pretrained + head vs. CNN from scratch")
st.markdown(
    f"Both models learn from the same **{n_per_class * len(classes)} photos** "
    f"({n_per_class} per flower) and are tested on the same "
    f"**{n_test} unseen photos**.",
)

config = (n_per_class, hidden, head_epochs, scratch_epochs)
if st.button("🚀 Train both models", type="primary"):
    st.session_state.tl_config = config
if st.session_state.get("tl_config") != config:
    st.info("Press **Train both models** to compare them (takes a few seconds).")
    show_takeaway()
    st.stop()

with st.spinner("Training the head and the from-scratch CNN..."):
    head_res, scratch_res = train_both(*config)

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("Pretrained + head: test accuracy", f"{head_res['accuracy']:.0%}")
with c2:
    metric_card(
        "From scratch: test accuracy",
        f"{scratch_res['accuracy']:.0%}",
        "color:#f472b6",
    )
with c3:
    metric_card("Weights trained (head)", f"{head_res['params']:,}")
with c4:
    metric_card(
        "Weights trained (scratch)",
        f"{scratch_res['params']:,}",
        "color:#f472b6",
    )
st.caption(
    f"Random guessing would score {1 / len(classes):.0%}. The head trains only its "
    "own small layer; the 400,000 weights of the frozen MobileNetV2 are reused "
    "unchanged. Training took "
    f"{head_res['seconds']:.1f} s (head) and {scratch_res['seconds']:.1f} s (scratch).",
)

tab_head, tab_scratch = st.tabs(["Pretrained + head", "CNN from scratch"])
with tab_head:
    history_charts(head_res["history"], color_train="#fbbf24")
with tab_scratch:
    history_charts(scratch_res["history"], color_train="#fbbf24")
st.caption(
    f"Here the validation curve uses the {n_test} test photos. With only a few training "
    "photos, the from-scratch CNN quickly reaches high training accuracy but stays "
    "poor on the test photos: it memorises instead of learning what a flower is.",
)

# Step 4: predictions
st.subheader("Step 4: Predictions on test photos")
_, test_idx = split_indices(labels, n_per_class)
rng = np.random.default_rng(n_per_class)
shown = rng.choice(len(test_idx), 8, replace=False)
cols = st.columns(8)
for col, i in zip(cols, shown, strict=True):
    img_idx = test_idx[i]
    head_pred = int(head_res["probs"][i].argmax())
    scratch_pred = int(scratch_res["probs"][i].argmax())
    col.image(data["images"][img_idx], width="stretch")
    col.markdown(
        f"<small>True: **{classes[labels[img_idx]]}**<br>"
        f"Head: {'✅' if head_pred == labels[img_idx] else '❌'} "
        f"{classes[head_pred]}<br>"
        f"Scratch: {'✅' if scratch_pred == labels[img_idx] else '❌'} "
        f"{classes[scratch_pred]}</small>",
        unsafe_allow_html=True,
    )

# Step 5: your own photo
st.subheader("Step 5: Try your own flower photo")
upload = st.file_uploader(
    "Upload a photo of a daisy, dandelion, rose, sunflower or tulip",
    type=["jpg", "jpeg", "png"],
)
if upload is not None:
    import tensorflow as tf

    # Run the backbone once per photo, not on every rerun (e.g. a slider change)
    cached = st.session_state.get("tl_upload")
    if cached is None or cached["id"] != upload.file_id:
        st.session_state.pop("tl_upload", None)
        img = center_crop_96(upload)
        try:
            backbone = load_backbone()
        except Exception:  # noqa: BLE001
            cached = None
        else:
            x = tf.keras.applications.mobilenet_v2.preprocess_input(
                img[None].astype("float32"),
            )
            features = np.asarray(backbone(x, training=False))
            cached = {"id": upload.file_id, "img": img, "features": features}
            st.session_state.tl_upload = cached
    if cached is None:
        st.error("Could not download the MobileNetV2 weights. Try again later.")
    else:
        img, features = cached["img"], cached["features"]
        head = build_head(len(classes), hidden)
        head.set_weights(head_res["weights"])
        probs = np.asarray(head(features, training=False))[0]
        del head
        c1, c2 = st.columns([1, 3])
        c1.image(img, caption="What the network sees (96x96)", width="stretch")
        with c2:
            st.markdown(f"**Prediction: {classes[int(probs.argmax())]}**")
            st.altair_chart(
                confidence_chart(probs, classes, height=180),
                width="stretch",
            )
        st.caption(
            "The head only knows these 5 flowers: a photo of anything else still gets "
            "squeezed into one of them.",
        )

show_takeaway()
