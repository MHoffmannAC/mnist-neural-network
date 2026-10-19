import base64
import io
from itertools import pairwise

import matplotlib as mpl
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from pages.utils.dl import (
    DIGIT_CLASSES,
    confidence_chart,
    digit_canvas,
    ensure_model,
    evaluation_section,
    history_charts,
    history_of,
    is_training,
    load_mnist,
    model_of,
    run_training,
    training_buttons,
    training_status,
)
from pages.utils.ui import advanced_mode, page_intro, preset_buttons, takeaway, term

# --- Page Configuration & CSS ---
st.set_page_config(layout="wide", page_title="Neural Net Playground")

st.markdown(
    """
<style>
    .reportview-container {
        background-color: #0f172a;
        color: #e2e8f0;
    }
    .sidebar .sidebar-content {
        background-color: #1e293b;
    }
    h1, h2, h3 {
        color: #f8fafc;
        font-family: 'Inter', sans-serif;
    }
    .metric-container {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 0.75rem;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .metric-value {
        font-family: monospace;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .stButton>button {
        background-color: #2563eb;
        color: white;
        border-radius: 9999px;
        border: none;
        padding: 0.5rem 2rem;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #1d4ed8;
    }
    .prediction-bar-container {
        display: flex;
        align-items: center;
        margin-bottom: 0.25rem;
        width: 100%;
    }
    .prediction-label {
        width: 20px;
        font-family: monospace;
        font-weight: bold;
        color: #94a3b8;
    }
    .prediction-bar-bg {
        flex-grow: 1;
        background-color: #0f172a;
        height: 12px;
        border-radius: 9999px;
        margin: 0 10px;
        overflow: hidden;
    }
    .prediction-bar-fill {
        height: 100%;
        background-color: #10b981;
        transition: width 0.3s ease;
    }
    .prediction-value {
        width: 40px;
        font-family: monospace;
        font-size: 0.8rem;
        color: #94a3b8;
        text-align: right;
    }
</style>
""",
    unsafe_allow_html=True,
)

# --- Model Building ---
P = "nn"  # session-state prefix for this page's model and training history


def build_compiled_model(layers, activation, lr):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Flatten(input_shape=(28, 28, 1)))
    regularizer = tf.keras.regularizers.l2(0.0001)

    for units in layers:
        model.add(
            tf.keras.layers.Dense(
                units,
                activation=activation,
                kernel_regularizer=regularizer,
            ),
        )
    model.add(
        tf.keras.layers.Dense(
            10,
            activation="softmax",
            kernel_regularizer=regularizer,
        ),
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_activation_extractor(model):
    """Model that returns every layer's output; built once per model, not per rerun."""
    cached = st.session_state.get("nn_extractor")
    if cached is None or cached[0] is not model:
        extractor = tf.keras.Model(
            inputs=model.inputs[0],
            outputs=[layer.output for layer in model.layers],
        )
        st.session_state.nn_extractor = (model, extractor)
        return extractor
    return cached[1]


# --- Utility Functions ---
def get_effective_receptive_field(model, target_layer_idx, node_idx):
    """Back-projects weights to visualize what a neuron is looking for in the 28x28 input."""
    w_matrix = model.layers[target_layer_idx].get_weights()[0]
    eff_weights = w_matrix[:, node_idx]

    for l in range(target_layer_idx - 1, 0, -1):
        prev_w = model.layers[l].get_weights()[0]
        eff_weights = np.dot(prev_w, eff_weights)

    return eff_weights.reshape((28, 28))


def get_rf_base64(model, target_layer_idx, node_idx):
    eff_weights = get_effective_receptive_field(model, target_layer_idx, node_idx)
    max_abs = np.percentile(np.abs(eff_weights), 98) + 1e-12
    norm_w = np.clip(eff_weights / max_abs, -1.0, 1.0)

    cmap = mpl.colormaps["RdBu"]
    mapped_img = cmap((norm_w + 1) / 2)
    img = Image.fromarray((mapped_img * 255).astype(np.uint8))
    img = img.resize((84, 84), Image.Resampling.NEAREST)

    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def array_to_base64(arr, cmap_name="viridis", symmetric=False):
    """Helper to convert a gradient/saliency 2D array to a base64 image with robust normalization."""
    # Robust check for zero arrays to prevent "purple square" Viridis(0) issues
    max_val = np.max(np.abs(arr))
    if max_val < 1e-15:
        # Return a slightly transparent dark square to match the theme
        img = Image.new("RGB", (84, 84), (15, 23, 42))
    else:
        if symmetric:
            abs_arr = np.abs(arr)
            limit = np.percentile(abs_arr, 99.5) + 1e-12
            norm_arr = np.clip(arr / limit, -1.0, 1.0)
            norm_arr = (norm_arr + 1) / 2
        else:
            # Stretch the feature map to full viridis range for visibility
            mn, mx = np.min(arr), np.max(arr)
            norm_arr = (arr - mn) / (mx - mn + 1e-12)

        cmap = mpl.colormaps[cmap_name]
        mapped_img = cmap(norm_arr)
        img = Image.fromarray((mapped_img * 255).astype(np.uint8))
        img = img.resize((84, 84), Image.Resampling.NEAREST)

    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def compute_all_saliencies(model, test_input):
    """Calculates activation maps by multiplying Input * Effective Weights (Template)."""
    if is_training(P) or test_input is None:
        return None

    # test_input is (1, 28, 28, 1) -> get (28, 28)
    input_img = test_input[0, :, :, 0]
    saliencies = [None]

    # Iterate through each layer (excluding Flatten at 0)
    for l_idx in range(1, len(model.layers)):
        layer_sals = []
        # FIX: Use .units instead of .output_shape[1] to avoid AttributeError
        num_nodes = model.layers[l_idx].units

        for n_idx in range(num_nodes):
            # Get the "template" of what this neuron is looking for
            template = get_effective_receptive_field(model, l_idx, n_idx)

            # The "Feature Map" is the input image masked by the template
            # This shows exactly which drawn pixels are contributing to the activation
            feature_map = input_img * template
            layer_sals.append(feature_map)

        saliencies.append(layer_sals)

    return saliencies


def draw_network_svg(layers_config, activations=None, model=None, saliencies=None):
    """Generates an SVG string representing the neural network architecture with tooltips."""
    width = 700
    height = 500
    rendered_layers = []

    # Input nodes visual (5 top, ellipsis, 5 bottom)
    in_indices = list(range(5)) + ["dots"] + list(range(784 - 5, 784))
    in_nodes = []
    for idx in in_indices:
        if idx == "dots":
            in_nodes.append(
                {"id": "dots", "val": 0, "rf": "", "sal": "", "real_idx": None},
            )
        else:
            in_nodes.append(
                {
                    "id": f"in_{idx}",
                    "val": (activations[0][idx] if activations else 0),
                    "rf": "",
                    "sal": "",
                    "real_idx": idx,
                },
            )
    rendered_layers.append(in_nodes)

    # Hidden layers
    for l_idx, units in enumerate(layers_config):
        layer_acts = (
            activations[l_idx + 2]
            if activations and len(activations) > l_idx + 2
            else np.zeros(units)
        )
        nodes = []
        for i in range(units):
            # Speed optimization: Only generate images if training is paused
            rf_b64 = ""
            sal_b64 = ""
            if not is_training(P):
                rf_b64 = get_rf_base64(model, l_idx + 1, i) if model else ""
                sal_b64 = (
                    array_to_base64(
                        saliencies[l_idx + 1][i], cmap_name="viridis", symmetric=False,
                    )
                    if saliencies and len(saliencies) > l_idx + 1
                    else ""
                )

            nodes.append(
                {
                    "id": f"h_{l_idx}_{i}",
                    "val": layer_acts[i],
                    "rf": rf_b64,
                    "sal": sal_b64,
                    "real_idx": i,
                },
            )
        rendered_layers.append(nodes)

    # Output layer
    out_acts = activations[-1] if activations else np.zeros(10)
    out_nodes = []
    for i in range(10):
        rf_b64 = ""
        sal_b64 = ""
        if not is_training(P):
            rf_b64 = get_rf_base64(model, len(layers_config) + 1, i) if model else ""
            sal_b64 = (
                array_to_base64(saliencies[-1][i], cmap_name="viridis", symmetric=False)
                if saliencies
                else ""
            )
        out_nodes.append(
            {
                "id": f"out_{i}",
                "val": out_acts[i],
                "rf": rf_b64,
                "sal": sal_b64,
                "real_idx": i,
            },
        )
    rendered_layers.append(out_nodes)

    col_width = width / len(rendered_layers)
    coords = []
    for c_idx, layer in enumerate(rendered_layers):
        x = col_width * c_idx + (col_width / 2)
        row_height = height / max(1, len(layer))
        layer_coords = []
        for r_idx, node in enumerate(layer):
            y = (
                (height / 2)
                - ((len(layer) * min(row_height, 40)) / 2)
                + (r_idx * min(row_height, 40))
                + 20
            )
            layer_coords.append(
                (
                    x,
                    y,
                    node["val"],
                    node["id"],
                    node["rf"],
                    node["sal"],
                    row_height,
                    node["real_idx"],
                ),
            )
        coords.append(layer_coords)

    svg_lines = []
    svg_nodes = []
    svg_tooltips = []

    # Connection logic
    for i in range(len(coords) - 1):
        weights = None
        max_abs_w = 1.0
        if model:
            weights = model.layers[i + 1].get_weights()[0]
            max_abs_w = np.max(np.abs(weights)) + 1e-10

        layer_src_vals = [node[2] for node in coords[i] if node[3] != "dots"]
        layer_dst_vals = [node[2] for node in coords[i + 1] if node[3] != "dots"]

        max_src = max(layer_src_vals) if layer_src_vals and i > 0 else 1.0
        max_dst = max(layer_dst_vals) if layer_dst_vals else 1.0

        if max_src < 1e-6:
            max_src = 1.0
        if max_dst < 1e-6:
            max_dst = 1.0

        for node_a in coords[i]:
            if node_a[3] == "dots":
                continue
            norm_src = float(np.clip(node_a[2] / max_src, 0, 1))

            for node_b in coords[i + 1]:
                if node_b[3] == "dots":
                    continue
                norm_dst = float(np.clip(node_b[2] / max_dst, 0, 1))

                # OPTIMIZATION: Only draw significant connections during training to save SVG bandwidth
                if is_training(P):
                    if norm_dst < 0.2:
                        continue

                min_opacity = 0.15
                opacity = (
                    min(
                        0.9,
                        min_opacity + norm_dst * 0.4 + (norm_src * norm_dst) * 0.35,
                    )
                    if activations
                    else 0.1
                )
                min_width = 0.8
                stroke_w = min_width
                color = "#475569"

                if weights is not None:
                    idx_src = node_a[7]
                    idx_dst = node_b[7]
                    w_val = weights[idx_src, idx_dst]
                    stroke_w = min_width + 4.0 * (abs(w_val) / max_abs_w)
                    color = "#3b82f6" if activations else "#64748b"

                svg_lines.append(
                    f'<line x1="{node_a[0]}" y1="{node_a[1]}" x2="{node_b[0]}" y2="{node_b[1]}" stroke="{color}" stroke-width="{stroke_w}" opacity="{opacity}" />',
                )

    for c_idx, layer in enumerate(coords):
        is_output = c_idx == len(coords) - 1
        layer_vals = [node[2] for node in layer if node[3] != "dots"]
        layer_max = max(layer_vals) if layer_vals and max(layer_vals) > 0 else 1.0

        for node in layer:
            x, y, val, nid, rf_b64, sal_b64, row_height, _ = node
            if nid == "dots":
                svg_nodes.append(
                    f'<text x="{x}" y="{y}" fill="#64748b" font-size="20" text-anchor="middle">⋮</text>',
                )
                continue

            intensity = (
                float(np.clip(val, 0, 1))
                if is_output
                else float(np.clip(val / layer_max, 0, 1))
            )
            if not activations:
                intensity = 0.0

            base_color = "16, 185, 129" if is_output else "59, 130, 246"
            bg_color = f"rgba({base_color}, {0.2 + 0.8 * intensity})"
            r = min(12 if c_idx > 0 else 6, max(3, (row_height / 2) - 1.5))

            svg_nodes.append(
                f'<circle cx="{x}" cy="{y}" r="{r}" fill="{bg_color}" stroke="#1e293b" stroke-width="2" />',
            )

            if is_output:
                label = nid.split("_")[1]
                svg_nodes.append(
                    f'<text x="{x + 20}" y="{y + 4}" fill="#e2e8f0" font-family="monospace" font-size="12">{label}</text>',
                )

            # Tooltips are hidden during training to prevent UI stuttering
            if rf_b64:
                # Dynamic positioning to avoid clipping
                width_bg = 188 if saliencies else 94

                # Horizontal placement
                dx = 15
                if x > width - width_bg - 30:
                    dx = -width_bg - 15

                # Vertical placement
                dy = -42
                if y < 110:
                    dy = 40
                elif y > height - 110:
                    dy = -75

                act_text = f"Act: {val:.3f}" if activations is not None else "Act: --"

                # Internal layout relative to (dx, dy)
                rect_x = dx - 5
                rect_y = dy - 32
                text_header_x = dx + 42
                text_act_x = dx + (width_bg / 2) - 5
                text_y_header = dy - 18
                text_y_act = dy - 5

                sal_svg = ""
                if saliencies and sal_b64:
                    sal_svg = f'<text x="{dx + 42 + 94}" y="{text_y_header}" class="tooltip-text" text-anchor="middle">FEATURE MAP</text><image href="data:image/png;base64,{sal_b64}" x="{dx + 94}" y="{dy}" width="84" height="84" />'

                svg_tooltips.append(
                    f'<g class="tooltip-container" transform="translate({x}, {y})">'
                    f'<circle cx="0" cy="0" r="{max(r + 5, 15)}" fill="transparent" />'
                    f'<g class="tooltip">'
                    f'<rect x="{rect_x}" y="{rect_y}" width="{width_bg}" height="122" class="tooltip-bg"/>'
                    f'<text x="{text_act_x}" y="{text_y_act}" class="tooltip-text" text-anchor="middle" style="fill:#38bdf8;">{act_text}</text>'
                    f'<text x="{text_header_x}" y="{text_y_header}" class="tooltip-text" text-anchor="middle">PATTERN</text>'
                    f'<image href="data:image/png;base64,{rf_b64}" x="{dx}" y="{dy}" width="84" height="84" />'
                    f"{sal_svg}"
                    f"</g></g>",
                )

    svg = (
        f'<svg width="100%" height="{height}" xmlns="http://www.w3.org/2000/svg">'
        f"<style>.tooltip-container {{ cursor: pointer; }} .tooltip {{ visibility: hidden; opacity: 0; transition: opacity 0.2s; pointer-events: none; }} .tooltip-container:hover .tooltip {{ visibility: visible; opacity: 1; }} .tooltip-bg {{ fill: #0f172a; stroke: #334155; stroke-width: 1; rx: 4; }} .tooltip-text {{ fill: #94a3b8; font-family: monospace; font-size: 10px; font-weight: bold; }}</style>"
        f"<g>{''.join(svg_lines)}"
        f"{''.join(svg_nodes)}"
        f"{''.join(svg_tooltips)}</g>"
        f"</svg>"
    )
    return svg


# --- Sidebar UI ---
MAX_LAYERS = 5
PRESETS = {
    "0 hidden layers": {"nn_hidden": 0, "nn_lr": 0.001, "nn_act": "relu"},
    "Tiny network": {"nn_hidden": 1, "nn_units_0": 2, "nn_lr": 0.001, "nn_act": "relu"},
    "LR = 0.1": {"nn_hidden": 2, "nn_units_0": 16, "nn_units_1": 16, "nn_lr": 0.1},
    "Sigmoid": {
        "nn_hidden": 2,
        "nn_units_0": 16,
        "nn_units_1": 16,
        "nn_lr": 0.001,
        "nn_act": "sigmoid",
    },
}
# Widget defaults live in session state, so the presets can overwrite them
for key, default in {
    "nn_hidden": 2,
    "nn_lr": 0.001,
    "nn_act": "relu",
    **{f"nn_units_{i}": 16 for i in range(MAX_LAYERS)},
}.items():
    st.session_state.setdefault(key, default)

with st.sidebar:
    st.title("⚙️ Hyperparameters")
    advanced = advanced_mode()
    st.markdown("### Architecture")
    num_hidden = st.number_input(
        "Hidden Layers", 0, MAX_LAYERS, key="nn_hidden", help=term("hidden_layer"),
    )
    layers_config = [
        st.slider(
            f"Neurons in Layer {i + 1}", 1, 32, key=f"nn_units_{i}", help=term("neuron"),
        )
        for i in range(num_hidden)
    ]

    st.markdown("### Training Settings")
    train_size = st.selectbox(
        "Training Data Size",
        [4000, 10000, 30000, 60000],
        index=3,
        help=term("training_size"),
    )
    lr = st.selectbox(
        "Learning Rate",
        [0.0001, 0.001, 0.01, 0.1],
        key="nn_lr",
        help=term("learning_rate"),
    )
    activation = st.selectbox(
        "Activation",
        ["relu", "sigmoid", "tanh"],
        key="nn_act",
        help=term("activation"),
    )
    epochs = st.number_input("Max Epochs", min_value=1, value=50, help=term("epoch"))
    update_freq = 1
    if advanced:
        update_freq = st.selectbox(
            "Update UI every N Epochs",
            [1, 2, 5, 10, 20, 50, 100],
            index=0,
            help="Fewer redraws make training faster.",
        )

    def build():
        return build_compiled_model(layers_config, activation, lr)

    ensure_model(
        P,
        {"layers": layers_config, "activation": activation, "lr": lr, "train_size": train_size},
        build,
    )

    st.markdown("---")
    training_buttons(P, epochs, build)

model = model_of(P)
history = history_of(P)

# --- Main App Layout ---
st.title("🧠 Neural Network Playground")
page_intro(
    "A neural network learns to recognise handwritten digits (the MNIST dataset) from "
    "thousands of examples. Each neuron combines its inputs with learned weights; "
    "layer by layer, the network turns 784 pixels into a probability for each digit "
    "from 0 to 9.",
    [
        "Press **Train / Resume** and watch the loss fall and the accuracy rise.",
        "Draw a digit under *Live Testing* and check the confidence bars.",
        "Try the presets below: **0 hidden layers** is plain logistic regression. How "
        "much accuracy do the hidden layers add?",
        "**LR = 0.1**: what happens to the loss curve when the steps are too big?",
        "After training, pause and scroll down: which digits does the network confuse?",
    ],
)
with st.expander("📖 Neurons, layers, epochs and the learning rate in 1 minute"):
    st.markdown(
        """
- **Neuron:** multiplies each input by a *weight*, adds them up (plus a *bias*) and
  passes the sum through an *activation function* such as ReLU (`max(0, x)`).
- **Layer:** a row of neurons that all look at the same inputs. The input layer is the
  784 pixels, the output layer has one neuron per digit. *Hidden* layers in between
  build up more complex patterns from simple ones.
- **Training:** the network guesses, measures how wrong it was (the **loss**), and nudges
  every weight a little in the direction that lowers the loss (*gradient descent*).
- **Epoch:** one pass over all training images. Each epoch consists of many small
  updates, one per *batch* of 128 images.
- **Learning rate:** how big each nudge is. Too small and learning crawls; too big and
  the weights overshoot and the loss jumps around.
""",
    )
st.markdown("**Try this:**")
preset_buttons(PRESETS)

sizes = [784, *layers_config, 10]
param_formula = " + ".join(f"{a}×{b} + {b}" for a, b in pairwise(sizes))
st.markdown(
    f"**Architecture:** {' → '.join(map(str, sizes))} | "
    f"**{model.count_params():,} weights to learn**",
    help=f"Each neuron has one weight per input plus one bias: {param_formula}.",
)
training_status(P, epochs)

data = load_mnist()
x_train, y_train = data.x_train[:train_size], data.y_train[:train_size]
col_network, col_testing = st.columns([2, 1])

test_input, activations, saliencies = None, None, None

with col_testing:
    st.markdown("### ✍️ Live Testing")
    input_method = st.radio(
        "Input Method:",
        ["Draw Manually", "Random Example"],
        horizontal=True,
    )

    if input_method == "Draw Manually":
        drawn = digit_canvas("canvas")
        if drawn is not None:
            test_input = drawn.reshape(1, 28, 28, 1)
    else:
        if (
            st.button("🎲 Load Random Image")
            or st.session_state.get("random_test_idx") is None
        ):
            st.session_state.random_test_idx = np.random.randint(0, len(data.x_live))
        idx = st.session_state.random_test_idx
        test_input = data.x_live[idx].astype("float32").reshape(1, 28, 28, 1)
        st.image(test_input[0, :, :, 0], width=140, clamp=True)

    if test_input is not None:
        extractor = get_activation_extractor(model)
        # Direct call instead of .predict(): no per-call predict function / dataset
        activations_list = extractor(test_input, training=False)
        activations = [test_input.flatten()] + [
            np.asarray(a).flatten() for a in activations_list
        ]

        if not is_training(P):
            saliencies = compute_all_saliencies(model, test_input)

        st.markdown("**Softmax Confidence**", help=term("softmax"))
        st.altair_chart(confidence_chart(activations[-1], DIGIT_CLASSES), width="stretch")

    elif input_method == "Draw Manually":
        st.info("Draw something to test.")

with col_network:
    st.markdown("### ⚡ Network Architecture")
    st.caption("Hover over neurons to inspect Receptive Fields & Feature Maps!")
    svg_string = draw_network_svg(layers_config, activations, model, saliencies)
    st.markdown(svg_string, unsafe_allow_html=True)

st.markdown("---")
st.markdown("### 📊 Metrics Tracking")
history_charts(history)
if history["loss"]:
    st.caption(
        "Watch the gap between the two lines: the network only *sees* the training "
        "images, the validation images are kept aside to check that it generalises. "
        "The loss also includes a tiny L2 penalty (0.0001 × the squared weights) "
        "that keeps the weights small.",
        help=term("l2"),
    )

st.markdown("### 🔎 Where does the network go wrong?")
evaluation_section(P, data.x_val, data.y_val, DIGIT_CLASSES)

takeaway(
    "Even a tiny network with a few thousand weights reads handwriting surprisingly "
    "well: one hidden layer already beats plain logistic regression. With 60,000 "
    "training images, these small networks hardly overfit; the *Overfitting "
    "(Fashion-MNIST)* page shows what happens when the data is scarce.",
)

run_training(
    P,
    x_train,
    y_train,
    (data.x_val, data.y_val),
    max_epochs=epochs,
    epochs_per_update=update_freq,
)
