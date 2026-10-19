import gc

import altair as alt
import matplotlib as mpl
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from scipy.signal import correlate2d

from pages.utils.dl import (
    DIGIT_CLASSES,
    confidence_chart,
    digit_canvas,
    ensure_model,
    epoch_of,
    evaluation_section,
    history_charts,
    history_of,
    is_training,
    load_mnist,
    model_of,
    model_version,
    run_training,
    shift_image,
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

st.set_page_config(layout="wide", page_title="CNN Playground")
apply_base_css("blue")

P = "cnn"  # session-state prefix for this page's model and training history
SHIFTS = list(range(7))  # pixels, for the translation-robustness test
SHIFT_SAMPLE = 2000  # validation images used for the shift test

KERNELS = {
    "Vertical edges": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=float),
    "Horizontal edges": np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=float),
    "Diagonal edges": np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=float),
    "Blur": np.full((3, 3), 1 / 9),
    "Sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=float),
}


# --- Models ---
def build_cnn(filters1, filters2, lr):
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(filters1, 3, activation="relu", name="conv1"),
            tf.keras.layers.MaxPooling2D(name="pool1"),
            tf.keras.layers.Conv2D(filters2, 3, activation="relu", name="conv2"),
            tf.keras.layers.MaxPooling2D(name="pool2"),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(10, activation="softmax"),
        ],
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_dense(units, lr):
    """A dense network like the 'Neural Network' page's, for the head-to-head."""
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(28, 28, 1)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(units, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ],
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_feature_extractor(model):
    """Model returning conv1 / conv2 outputs; built once per model, not per rerun."""
    cached = st.session_state.get("cnn_extractor")
    if cached is None or cached[0] is not model:
        extractor = tf.keras.Model(
            inputs=model.inputs[0],
            outputs=[model.get_layer("conv1").output, model.get_layer("conv2").output],
        )
        st.session_state.cnn_extractor = (model, extractor)
        return extractor
    return cached[1]


def shift_accuracy(model, x, y):
    """Accuracy when every image is moved right by 0..6 pixels."""
    accs = []
    for dx in SHIFTS:
        shifted = np.roll(x, dx, axis=2)  # MNIST digits have empty borders
        with tf.device("/CPU:0"):
            probs = model.predict(shifted, batch_size=500, verbose=0)
        accs.append(float(np.mean(probs.argmax(axis=1) == y)))
    return accs


# --- Image helpers ---
def to_rgb(arr, cmap="RdBu", symmetric=True, scale=8):
    """2D array -> upscaled RGB uint8 image (nearest neighbour)."""
    if symmetric:
        lim = np.abs(arr).max() + 1e-12
        norm = (arr / lim + 1) / 2
    else:
        norm = (arr - arr.min()) / (arr.max() - arr.min() + 1e-12)
    rgb = (mpl.colormaps[cmap](norm)[:, :, :3] * 255).astype(np.uint8)
    return np.kron(rgb, np.ones((scale, scale, 1), dtype=np.uint8))


def kernel_table(kernel):
    return (
        pd.DataFrame(kernel)
        .round(2)
        .style.format("{:g}")
        .background_gradient(
            cmap="RdBu",
            vmin=-np.abs(kernel).max(),
            vmax=np.abs(kernel).max(),
            axis=None,
        )
    )


def max_pool(img):
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    return img[:h, :w].reshape(h // 2, 2, w // 2, 2).max(axis=(1, 3))


# --- Sidebar ---
PRESETS = {
    "Tiny CNN (2 + 4 filters)": {"cnn_f1": 2, "cnn_f2": 4},
    "Default (8 + 16)": {"cnn_f1": 8, "cnn_f2": 16},
    "Bigger (16 + 32)": {"cnn_f1": 16, "cnn_f2": 32},
}
st.session_state.setdefault("cnn_f1", 8)
st.session_state.setdefault("cnn_f2", 16)

with st.sidebar:
    st.title("🖼️ CNN Settings")
    advanced = advanced_mode()
    st.markdown("### Architecture")
    filters1 = st.select_slider(
        "Filters in Conv layer 1",
        [2, 4, 8, 16, 32],
        key="cnn_f1",
        help="How many different 3×3 patterns the first layer learns to look for.",
    )
    filters2 = st.select_slider(
        "Filters in Conv layer 2",
        [4, 8, 16, 32, 64],
        key="cnn_f2",
        help="The second layer combines the first layer's patterns into larger shapes.",
    )
    st.markdown("### Training Settings")
    train_size = st.selectbox(
        "Training Data Size",
        [4000, 10000, 30000, 60000],
        index=1,
        help=term("training_size"),
    )
    epochs = st.number_input(
        "Max Epochs",
        min_value=1,
        max_value=50,
        value=10,
        help=term("epoch"),
    )
    lr, update_freq = 0.001, 1
    if advanced:
        lr = st.selectbox(
            "Learning Rate",
            [0.0001, 0.001, 0.01],
            index=1,
            help=term("learning_rate"),
        )
        update_freq = st.selectbox("Update UI every N Epochs", [1, 2, 5], index=0)

    def build():
        return build_cnn(filters1, filters2, lr)

    config = {"f1": filters1, "f2": filters2, "lr": lr, "train_size": train_size}
    if st.session_state.get("cnn_config") != config:
        # The dense comparison and shift results belong to the old model
        for key in ("cnn_dense", "cnn_shift"):
            st.session_state.pop(key, None)
        gc.collect()
    ensure_model(P, config, build)

    st.markdown("---")
    training_buttons(P, epochs, build)

model = model_of(P)
history = history_of(P)
data = load_mnist()
x_train, y_train = data.x_train[:train_size], data.y_train[:train_size]

# --- Main UI ---
st.title("🖼️ Convolutional Neural Network")
page_intro(
    "A dense network looks at all 784 pixels at once and has to learn a separate weight "
    "for every pixel position. A **convolutional** network instead slides small 3×3 "
    "*filters* over the image, looking for local patterns like edges and curves, "
    "wherever they appear. Fewer weights, better at images.",
    [
        "Draw a digit in *Step 1* and switch between the filters: which strokes light up?",
        "Train the CNN in *Step 2* and compare its accuracy and weight count with the "
        "dense network in *Step 4*.",
        "In *Step 4*, shift your digit sideways: which network keeps recognising it?",
    ],
)

# --- Step 1: Convolution by hand ---
st.header("Step 1: What does a filter do?")
st.write(
    "A filter is a tiny grid of numbers. It slides over the image; at each position it "
    "multiplies the 9 pixels under it by its 9 numbers and adds them up. Big result = "
    "*this pattern is here*. The result is a new image called a **feature map**.",
)
c_in, c_kernel, c_out, c_pool = st.columns([1.2, 1, 1, 1])
with c_in:
    st.markdown("**1. Input**")
    source = st.radio(
        "Image", ["Draw", "Random example"], horizontal=True, key="cnn_src"
    )
    if source == "Draw":
        drawn = digit_canvas("cnn_canvas", size=140)
    else:
        if st.button("🎲 New image") or "cnn_example" not in st.session_state:
            st.session_state.cnn_example = np.random.randint(len(data.x_live))
        drawn = data.x_live[st.session_state.cnn_example, :, :, 0].astype("float32")
        st.image(drawn, width=140, clamp=True)
with c_kernel:
    st.markdown("**2. Filter (3×3)**")
    kernel_name = st.selectbox(
        "Filter",
        [*KERNELS, "Custom"] if advanced else list(KERNELS),
        help=term("filter"),
    )
    if kernel_name == "Custom":
        kernel = st.data_editor(
            pd.DataFrame(KERNELS["Vertical edges"]),
            key="cnn_kernel",
            hide_index=True,
        ).to_numpy(dtype=float)
    else:
        kernel = KERNELS[kernel_name]
        st.dataframe(kernel_table(kernel), hide_index=True)
    st.caption("Blue = negative weight, red = positive.")
if drawn is not None:
    fmap = correlate2d(drawn, kernel, mode="valid")
    with c_out:
        st.markdown("**3. Feature map**")
        st.image(to_rgb(fmap, scale=5), width=140)
        st.caption("Red: the filter's pattern found. Blue: the opposite pattern.")
    with c_pool:
        st.markdown("**4. ReLU + max-pool**")
        st.image(
            to_rgb(
                max_pool(np.maximum(fmap, 0)), cmap="viridis", symmetric=False, scale=10
            ),
            width=140,
        )
        st.caption(
            "ReLU drops negative values; pooling keeps the strongest response in each "
            "2×2 block. Half the size, same information about *where roughly* the edge is.",
        )
else:
    c_out.info("Draw a digit to see the filter in action.")

# --- Step 2: Train ---
st.header("Step 2: Let the network learn its own filters")
st.write(
    "Instead of hand-picking filters, a CNN starts with random ones and learns them "
    "during training, exactly like the dense network learns its weights.",
)
st.markdown("**Try this:**")
preset_buttons(PRESETS)
st.markdown(
    f"**Architecture:** 28×28 image → Conv {filters1}×(3×3) → Pool → "
    f"Conv {filters2}×(3×3) → Pool → Dense 10 | **{model.count_params():,} weights to learn**",
    help="A conv filter has one weight per input pixel *and* input channel in its 3×3 "
    "window, plus a bias. The same filter is reused at every position, which is why a "
    "CNN needs so few weights.",
)
training_status(P, epochs)
history_charts(history)

# --- Step 3: Look inside ---
st.header("Step 3: Look inside the trained network")
if not history["loss"]:
    st.caption("Train the network first.")
elif is_training(P):
    st.caption("Pause training to inspect the filters and feature maps.")
else:
    w1 = model.get_layer("conv1").get_weights()[0]  # (3, 3, 1, filters1)
    st.markdown(
        "**Learned filters of layer 1** (blue = negative, red = positive weights)"
    )
    st.image(
        [to_rgb(w1[:, :, 0, i], scale=16) for i in range(w1.shape[-1])],
        width=56,
        caption=[f"#{i + 1}" for i in range(w1.shape[-1])],
    )
    if drawn is not None:
        maps1, maps2 = get_feature_extractor(model)(
            drawn.reshape(1, 28, 28, 1), training=False
        )
        st.markdown("**Feature maps for your image**: what each filter found")
        st.caption(f"Layer 1 ({filters1} maps, 26×26): mostly edges and strokes.")
        st.image(
            [
                to_rgb(maps1[0, :, :, i].numpy(), "viridis", symmetric=False, scale=3)
                for i in range(filters1)
            ],
            width=78,
        )
        st.caption(
            f"Layer 2 ({filters2} maps, 11×11): combinations of strokes, i.e. "
            "larger parts of digits. More abstract, harder for us to read.",
        )
        st.image(
            [
                to_rgb(maps2[0, :, :, i].numpy(), "viridis", symmetric=False, scale=6)
                for i in range(filters2)
            ],
            width=66,
        )
    st.markdown("**Where does the CNN go wrong?**")
    evaluation_section(P, data.x_val, data.y_val, DIGIT_CLASSES)

# --- Step 4: Head-to-head ---
st.header("Step 4: CNN vs. dense network")
st.write(
    "A dense network like the ones on the *Neural Network* page (784 pixels → one "
    "hidden layer of 32 neurons → 10 digits), trained on the same images for the same "
    "number of epochs.",
)
trained_epochs = epoch_of(P)
if not trained_epochs or is_training(P):
    st.caption("Train (and pause) the CNN first.")
else:
    # The dense net only depends on epochs and learning rate, not on the CNN run.
    dense_key = (trained_epochs, lr)
    dense = st.session_state.get("cnn_dense")
    if dense is not None and dense["key"] != dense_key:
        dense = None
    x_s, y_s = data.x_val[:SHIFT_SAMPLE], data.y_val[:SHIFT_SAMPLE]
    if dense is None and st.button(
        f"Train the dense network for {trained_epochs} epochs", type="primary"
    ):
        st.session_state.pop("cnn_dense", None)
        gc.collect()
        with st.spinner("Training the dense network..."), tf.device("/CPU:0"):
            dense_model = build_dense(32, lr)
            dense_model.fit(
                x_train, y_train, epochs=trained_epochs, batch_size=128, verbose=0
            )
        dense = st.session_state.cnn_dense = {
            "key": dense_key,
            "model": dense_model,
            "shift_acc": shift_accuracy(dense_model, x_s, y_s),
        }
    if dense is not None:
        cached = st.session_state.get("cnn_shift")
        if cached is None or cached[0] != model_version(P):
            cached = (model_version(P), shift_accuracy(model, x_s, y_s))
            st.session_state.cnn_shift = cached
        cnn_acc, dense_acc = cached[1], dense["shift_acc"]
        dense_params = dense["model"].count_params()

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            metric_card("CNN accuracy", f"{cnn_acc[0]:.1%}")
        with m2:
            metric_card("Dense accuracy", f"{dense_acc[0]:.1%}")
        with m3:
            metric_card("CNN weights", f"{model.count_params():,}")
        with m4:
            metric_card("Dense weights", f"{dense_params:,}")
        st.caption(f"Accuracy on {SHIFT_SAMPLE:,} validation images.")

        st.subheader("Shift the digits")
        st.write(
            "Both networks were trained on centred digits. What happens if we move "
            "every validation digit a few pixels to the right?",
        )
        shift_df = pd.DataFrame(
            {
                "Shift (pixels)": SHIFTS * 2,
                "Accuracy": cnn_acc + dense_acc,
                "Model": ["CNN"] * len(SHIFTS) + ["Dense"] * len(SHIFTS),
            },
        )
        st.altair_chart(
            alt.Chart(shift_df)
            .mark_line(point=True)
            .encode(
                x="Shift (pixels):O",
                y=alt.Y("Accuracy:Q", axis=alt.Axis(format=".0%")),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(range=["#60a5fa", "#f59e0b"]),
                ),
                tooltip=[
                    "Model",
                    "Shift (pixels)",
                    alt.Tooltip("Accuracy:Q", format=".1%"),
                ],
            )
            .properties(height=260),
            width="stretch",
        )
        st.caption(
            "Filters look for the same pattern everywhere, and pooling blurs exact "
            "positions, so the CNN copes better. It is not immune, though: big shifts "
            "still hurt. In practice we also train on shifted copies (*data "
            "augmentation*).",
        )

        if drawn is not None:
            st.markdown("**Try it with your own image:**")
            s1, s2 = st.columns(2)
            dx = s1.slider("Move right / left", -6, 6, 0)
            dy = s2.slider("Move down / up", -6, 6, 0)
            moved = shift_image(drawn, dx, dy).reshape(1, 28, 28, 1)
            p1, p2, p3 = st.columns([0.6, 1, 1])
            p1.image(moved[0, :, :, 0], width=110, clamp=True)
            for col, name, net in ((p2, "CNN", model), (p3, "Dense", dense["model"])):
                probs = np.asarray(net(moved, training=False))[0]
                col.markdown(
                    f"**{name}** says **{probs.argmax()}** ({probs.max():.0%})"
                )
                col.altair_chart(
                    confidence_chart(probs, DIGIT_CLASSES, height=100), width="stretch"
                )

takeaway(
    "Convolutions reuse the same small filter at every position. That needs far fewer "
    "weights than a dense layer, finds patterns wherever they are in the image, and "
    "stacks into a hierarchy: edges → strokes → digit parts → digits.",
)

run_training(
    P,
    x_train,
    y_train,
    (data.x_val, data.y_val),
    max_epochs=epochs,
    epochs_per_update=update_freq,
)
