# Roadmap: ML Playground for Data Science Beginners

Audience: students who are brand new to Data Science. Every page should answer
**"What is this model? What should I try? What did I just learn?"** before
exposing every knob.

Priority order: **Phase 0 → 1 → 2 (Time Series) → 3 (Deep Learning / CV) → 4 (UML/SML) → 5 (Consistency & polish) → 6 (New pages)**.

---

## Phase 0: Bugs & quick fixes ✅

- [x] **Wrong 2019 NFL schedule row:** the postseason start was set to the Super Bowl date. Fixed to `2020-01-04` in
      `data.py`, `data_prophet.py` and `ts_prophet.py`.
- [x] **SARIMA error message lost:** the exception text now goes into the slot the UI displays.
- [x] **CV page recomputed every fold on any click:** per-fold forecasts are now cached (`forecast_fold`), so
      switching the plotted metric no longer refits. The progress bar still shows real fits.
- [x] **CV `Mid_Date`** renamed to `Test_Start` (axis: "Test Window Start").
- [x] **Daily SARIMA with long seasonal periods:** the SARIMA page blocks `s > 31` on daily data with a hint to use
      Weekly (`s=52`). The CV page offers SARIMA only at Weekly/Monthly resolution.
- [x] **NN page leakage:** the MNIST test set is split into 5,000 validation + 5,000 live-testing images
      (it used to be all 10,000 for both).
- [x] **Navigation:** CV icon → `fact_check`. The CNN page is labelled "(coming soon)".

## Phase 1: Shared groundwork & beginner UX ✅

- [x] **Shared NFL schedule** (`pages/utils/nfl_schedule.py`): used by `data.py`, `data_prophet.py` and `ts_prophet.py`.
- [x] **Shared TS helpers** (`pages/utils/ts.py`): one cached `load_nfl_trends()` for all pages, `FREQ_MAP`/`PERIOD_MAP`,
      `resample_trends()` and `forecast_metrics()` (MAE/RMSE/MAPE).
- [x] **Shared styling** (`pages/utils/ui.py`): `apply_base_css(accent)` + `metric_card()`, used by the TS and data pages.
      Plus a dark theme in `.streamlit/config.toml`. (UML/SML pages still carry their own CSS; see Phase 4.)
- [x] **Guided building blocks** in `pages/utils/ui.py`: `page_intro()` (👋 Start here), `takeaway()` (🎓),
      `advanced_mode()` (sidebar toggle, remembered across pages) and `preset_buttons()` (one-click experiments).
  - Intros + takeaways are on Baselines, SARIMA, Prophet, CV and the NN page.
  - `advanced_mode()` and `preset_buttons()` are **not used yet**. Wiring them into each page is part of the
    per-page items in Phases 2–4.
- [x] **Glossary** (`pages/utils/glossary.py`, `term()` helper): tooltips on the SARIMA, CV, Baseline and NN controls.
- [x] **Homepage:** learning paths with links and difficulty levels. The Prophet app keeps the old homepage as
      `pages/start_prophet.py`, because it doesn't register the other pages.
- [x] **Memory (Streamlit Cloud):**
  - `enter_page()` (`pages/utils/state.py`, called in both entry points) clears the previous page's session state on
    every page switch. This also fixes NN/SVM sharing `history`/`is_training` keys.
  - Every `st.cache_*` now has `max_entries`.
  - NN: MNIST is loaded once as a shared read-only array (training sizes are views, no copies). Old models are freed
    on rebuild, and the layer-output extractor is built once per model.

**Rules for all new pages (memory):** bounded caches only; reuse the shared loaders; keep models in
`st.session_state` (cleared on page switch), never in an unbounded `cache_resource`; free replaced models
(`reset_training()` in `pages/utils/dl.py`); prefer weekly data and small architectures.

## Phase 2: Time Series ✅

- [x] **Shared models** (`pages/utils/ts_models.py`): baselines, ETS, SARIMA, ML features + recursive forecast,
      Prophet (+ NFL events), LSTM. Prophet and TensorFlow are imported lazily.
- [x] **Memory:** all SARIMA fits use `low_memory=True` (weekly s=52: ~600–800 MB → <25 MB, same results).
- [x] **macOS deadlock:** TensorFlow hangs if pyarrow (loaded by pandas/sklearn) was imported first. `app.py`
      imports TensorFlow first on macOS only. ⚠️ Not verified on Linux/Streamlit Cloud: if the NN/LSTM pages hang
      there, apply the same import there too.
- [x] **Baselines:** guided mode, comparison table of all baselines, drift caveat, link to the Leaderboard.
- [x] **SARIMA:** guided mode (small orders, fixed s, diagnostics follow d), Weekly default, diagnostics as
      Steps 1–3 in the recommended order, new Step 4 residual check (Ljung-Box), AIC explanation.
- [x] **Prophet:** guided sidebar (10 vs. 18 controls), 3 one-click presets, "Your experiments" MAE log.
- [x] **CV:** Holt-Winters, Random Forest and a lean SARIMA added; fold-by-fold stepper; runtime estimate.
- [x] **New pages:** Exponential Smoothing, ML Regression (incl. leakage demo), LSTM (live training), Leaderboard.
- [x] **Data pages:** "Used on" page links per dataset.

### Follow-ups
- [x] Weekly SARIMA CV with default settings took ~60 s (48 folds). Stride 0 ("automatic") now means one fold per
      season for slow models (SARIMA, Random Forest): 12 folds, ~15 s. Fast models keep stride = horizon.
- [ ] Check the dark theme and the new pages (TS + DL) visually in a browser (only tested headlessly with AppTest;
      headless Chrome screenshots only capture Streamlit's loading skeleton).
- [x] CNN "Random example" radio fell back to "Draw" after training: an `st.rerun()` fired in the sidebar *before*
      the radio was drawn dropped its value. `training_buttons()` now uses `on_click` callbacks (no early rerun).
      The same early-rerun pattern still exists in the sidebars of `ts-lstm`, `sml-tree`, `sml-svm`, `sml-log_reg`
      and `uml-kmeans`; switch them to callbacks if widgets there lose their values.

## Phase 3: Deep Learning / Computer Vision ✅

- [x] **Shared helpers** (`pages/utils/dl.py`): MNIST / Fashion-MNIST / flower loaders (float16 cache, half the RAM),
      digit canvas + preprocessing, live training loop with optional early stopping and augmentation, train-vs-val
      charts with an overfitting warning, confusion matrix + most-confident-mistakes gallery.
- [x] **Neural Network:** val loss tracked, train vs. val in one chart, confusion matrix + mistakes, guided
      "neurons/layers/epochs/LR" explainer, 4 presets, parameter count, update frequency behind Advanced.
- [x] **Gradient Descent** (`dl-perceptron.py`, first in the DL section): numpy neuron on two player roles,
      decision line, loss surface + descent path, LR presets 0.001 / 1 / 100 (measured).
- [x] **CNN** (`dl-cnn.py`): hand-picked kernels on a drawn digit (feature map, ReLU, max-pool), live training,
      learned filters + feature maps, head-to-head vs. dense (default: 5k vs. 25k weights), accuracy vs. shift
      curve and shiftable drawn digit.
- [x] **Fashion-MNIST & Overfitting** (`dl-fashion.py`): Dropout / L2 / augmentation (±1 px + flip; ±2 px hurt) /
      early stopping, kept-runs comparison (val accuracy, since Keras' val loss includes the L2 penalty),
      linear model on MNIST vs. Fashion. On 500 images remedies mainly shrink the gap (17% → 7% with augmentation);
      stacking all of them underfits in 40 epochs, which the page points out.
- [x] **Transfer Learning** (`dl-transfer.py`): frozen MobileNetV2 (alpha 0.35, 96×96) embeddings precomputed
      offline in `data/flowers_96.npz` (10 MB, 5×80 photos); head vs. scratch CNN (5 photos/class: 57% vs. 39%;
      50: 80% vs. 54%); backbone only loaded (~27 MB) for user uploads.
- [x] RAM measured locally (macOS, one process, AppTest): TensorFlow import 545 MB; after visiting and training on
      every DL page ~1.07 GB (NN page +160 MB incl. the MNIST cache, CNN +140, Fashion +70, Transfer +70). Three
      NN → CNN → Fashion cycles stay flat at ~1.0 GB, so there's no per-visit leak.
- [ ] ⚠️ Still not verified on Streamlit Cloud (Linux): if it runs out of memory, the first lever is TensorFlow itself
      (e.g. `tensorflow-cpu`), not the dataset caches.

<details><summary>Original Phase 3 plan</summary>


### Existing page

- [x] **Neural Network (`dl-nn_mnist.py`)**
  - Track **validation loss** (only val accuracy today) and plot train vs. val in one chart, so overfitting is visible.
  - Add a **confusion matrix** and a **"most confident mistakes"** gallery after training.
  - Guided intro: what a neuron, a layer, an epoch and a learning rate are. "Try this" presets: *0 hidden layers
    (= logistic regression)*, *tiny network*, *LR = 0.1 (diverges)*, *sigmoid vs. relu*.
  - Show the parameter count of the current architecture.
  - Hide "Update UI every N epochs" behind Advanced.

### New pages

- [x] **Gradient Descent / Perceptron (`dl-perceptron.py`)**: pure numpy, 2D toy data (e.g. the synthetic NFL player
      data from `pages/utils/ml.py`). Single neuron → decision line moving per step, loss curve, and a loss-surface
      contour with the descent path. LR slider shows too-small / good / too-large. Put this **first** in the DL section.
- [x] **CNN on MNIST (`dl-cnn.py`)**: replace "Under Construction".
  - Explain convolution with a hand-picked kernel (edge detector) on a drawn digit before any training.
  - Small CNN (Conv-Pool-Conv-Pool-Dense), live training, learned filters + feature maps for the drawn input.
  - Head-to-head vs. the dense NN: accuracy and parameter count. Shift the digit a few pixels to show translation robustness.
  - Reuse the canvas, preprocessing and training-loop code. Extract them into `pages/utils/dl.py` first.
- [x] **Fashion-MNIST & Overfitting (`dl-fashion.py`)**: harder dataset, small train subset to force overfitting.
      Toggles for Dropout, L2, Data Augmentation and Early Stopping, with train vs. val curves side by side.
      "Why MNIST is too easy" comparison.
- [x] **Transfer Learning (`dl-transfer.py`)**: pretrained MobileNetV2 (smallest variant, `alpha=0.35`, 96×96 input)
      as a frozen feature extractor + small trainable head on a small image set (e.g. a subset of
      `tf_flowers`, or NFL logos if a dataset exists). Compare with a CNN trained from scratch on the same few images.
  - Risk: weight download and RAM on Streamlit Cloud. Cache weights with `@st.cache_resource`, and consider
    precomputing embeddings offline and shipping them as `.npy`.

</details>

## Data page(s): keep in sync with every new page

- [x] Dataset registry with a `type` per entry: NFL Trends (timeseries), Synthetic Player Stats (tabular: scatter,
      per-role summary + descriptions, "simulated" note), MNIST / Fashion-MNIST / Flowers (image: samples per class,
      class balance, average image). Each card has "Used on" page links.
- [x] NFL Trends: Daily/Weekly/Monthly resolution toggle on the trend chart and a new "Year over Year" tab (one line
      per NFL year May–April, highlight seasons, average season, average per year).
- [x] The NFL Trends explorer lives in `pages/utils/trends_explorer.py`, shared by `data.py` and `data_prophet.py`
      (which now has no dataset selector), so the two can't drift apart any more.
- [x] (original item) Generalise `pages/data.py` from "one time-series CSV" to a **dataset registry** with a type per entry
      (`timeseries`, `image`, `tabular`), each with its own explorer view:
  - **NFL Google Trends** (existing): add a seasonal-plot / year-over-year view and a weekly/monthly resample toggle.
  - **Synthetic NFL Player Stats** (`generate_ml_data`, used by all UML/SML pages): scatter by role, role
    descriptions, note that the data is simulated.
  - **MNIST** (NN + CNN pages): sample grid per digit, class balance, the "average digit" image.
  - **Fashion-MNIST** (when its page lands): same image explorer with class names.
  - **Transfer-learning image set** (when its page lands): sample grid, source and licence.
- [x] Add a "Used on pages: …" line to each dataset card, linking to those pages.
- [x] `pages/data_prophet.py` (standalone Prophet app) must stay **NFL Trends only**. After the schedule module
      refactor, update it with the 2019 fix and the new trend views, but none of the image/tabular datasets.
      Drop the dataset selector there, since there is only one dataset.

## Phase 4: UML / SML ✅

- [x] **Shared helpers** (`pages/utils/ml.py`): `select_roles(key=...)` (presets can set roles), fixed `ROLE_COLORS` /
      `role_scale()`, `DEFAULT_ROLES` / `OVERLAP_ROLES`, `generate_ml_data(..., extra_features=True)` (Carries, Targets,
      Rush/Rec TD, Games = pure noise; Rush/Rec unchanged), `test_size_control()` / `split_players()` /
      `score_cards()` (checks underfitting before overfitting), `classification_report_section()` (confusion matrix +
      per-role precision/recall), `k_selection_section()` (elbow/BIC + silhouette), `k_distance_section()`,
      `cluster_match_section()` (ARI + crosstab). Confusion matrix chart shared with the DL pages.
- [x] **SML pages (tree, SVM, log-reg):** train/test split with both scores (test points drawn as diamonds),
      train-vs-test curves (tree: accuracy vs. depth), confusion matrix + precision/recall, shared CSS, guided/advanced,
      presets. Default roles are too clean to overfit (depth-15 tree: 100% / 95%), so the overfitting presets switch
      to `OVERLAP_ROLES` (tree depth 15: 100% / 82%; SVM C=100, γ=50: 100% / 84%). Log-reg barely overfits (max gap
      ~8%), and its takeaway says so.
- [x] **UML pages (KMeans, DBSCAN, GMM):** K helpers / k-distance plot, ARI vs. the real roles, shared CSS,
      guided/advanced, presets (KMeans K=2/4/7: ARI 0.33/0.95/0.68; DBSCAN eps 15/75/800; GMM K and covariance).
      DBSCAN now clusters raw yards, so eps is in yards. KMeans keys renamed to `km_*`.
- [x] **New pages:** Linear Regression (fit by hand vs. least squares, residuals, R², noise feature ≈ 0 weight),
      KNN (boundary vs. k, train/test across k, neighbour vote for a new player, scaling demo via a unit change),
      Random Forest & Boosting (accuracy vs. number of trees, importance: Games ≈ 1%), Hierarchical Clustering
      (Altair dendrogram + cut line, linkage presets: single linkage chains, ARI 0.65 vs. 0.95), PCA (2D intuition,
      scree plot, loadings, reconstruction, raw vs. standardised).

### Follow-ups
- [ ] Visual check in a browser (all Phase 4 work is tested headlessly only).
- [ ] UML/SML presets assume the default role selection unless they set the roles themselves.

## Phase 5: Consistency & polish (audit of all 26 pages, 2026-10-19)

Findings from a full read-through. Ordered by impact; file:line references are as of commit `14c6cc7`.

### 5.1 Bugs (fix first)
- [x] **Prophet refits when only the view changes:** `view_mode`/`date_range` are part of the config hash
      (`ts_prophet.py:115-116, 981`). The `cache_resource(max_entries=1)` model is shared by all users, so students
      evict each other's model. Key only on model fields; drop the per-session `model_lock` (no page prefix, no effect
      across sessions).
- [x] **Prophet country-holiday chart never shows:** checks a `bank_holidays` column Prophet never creates
      (`ts_prophet.py:1225-1230`).
- [x] **SARIMA at Yearly resolution crashes** (ACF slider `max < min`, `ts-sarima.py:225`) and ~15 points are useless
      for ARIMA: drop "Yearly" (`:74`).
- [x] **CV fold slider crashes with one fold** (`st.slider(1, 1)`, `ts-validation.py:299`).
- [x] **CV silently replaces failed models with Naive** (and caches it) (`ts-validation.py:63-65`): warn instead.
- [x] **Early `st.rerun()` before later widgets are drawn** (drops their values): `ts-lstm.py:97-103`,
      `sml-tree.py:147-154`, `sml-log_reg.py:178-184`, `sml-svm.py:144-150`, `uml-kmeans.py:179-190`,
      `dl-perceptron.py:150-160` (also shows a stale "⏸ Pause" label). Use `on_click` callbacks like `dl.training_buttons()`.
- [x] **CNN shows stale numbers after Reset:** `cnn_shift`/`cnn_dense` are keyed by epoch count only and survive
      `reset_training()` (`dl-cnn.py:380`).
- [x] **Global RNG:** `generate_ml_data` called `np.random.seed(42)`; it now uses its own `RandomState(42)` with
      the same draw order, so the data (and every preset result) is byte-identical.
- [ ] **A role's players change when an earlier role is toggled** (sequential draws, `ml.py` `generate_ml_data`).
      A per-role generator fixes it but changes the data, and a scan of 160 seeds found none where every preset
      still shows its effect (tree/SVM/log-reg/KNN overfitting gaps, forest > tree, DBSCAN = 4 clusters, single
      linkage chaining): with ~38 test players each story is close to a coin flip. Fix together with sturdier
      presets (more players per role or a larger default test set), then re-measure (scratchpad
      `measure_presets.py` pattern: metric cards per preset via AppTest).
- [ ] `tf.keras.utils.set_random_seed()` (`dl-fashion.py`, `dl-transfer.py`, `ts_models.py`) also reseeds numpy's
      and Python's global RNGs for every session; seed the Keras initialisers/`tf.random` only.
- [x] **k-distance off by one:** sklearn's `min_samples` counts the point itself, so the curve should use the
      (min_samples − 1)-th other neighbour (`ml.py:388`); the noise share in the caption is overstated.
- [x] **Early stopping edge cases** (`dl.py:324`): turning it on after the best epoch restores nothing although the
      UI says so; best weights are only saved with `epochs_per_update=1`.
- [ ] **Fashion page loads the full MNIST cache (~110 MB) for 10 thumbnails** in a collapsed expander
      (`dl-fashion.py:247`) and `linear_baselines` trains on both datasets: precompute the thumbnails and accuracies.
- [ ] Smaller: Baseline horizon card shows pandas codes ("52 W", `ts-baseline.py:246`); CV heading truncates model
      names ("Evaluating **Random** performance", `ts-validation.py:283`); TS pages draw title/intro only after
      fitting (blank page for up to ~15 s on CV); transfer page reruns the backbone on every rerun while a photo is
      uploaded (`dl-transfer.py:377`); toggling Advanced on the perceptron silently resets the run.

### 5.2 Stale or wrong texts
- [ ] Data starts **2010-01-01**, Baseline says "since 2009" (`ts-baseline.py:192, 368`).
- [ ] CV: "Since we are fitting SARIMA…" (`ts-validation.py:451`), but the default model is Seasonal Naive.
- [ ] CNN: "dense network from the *Neural Network* page (one hidden layer of 32 neurons)" (`dl-cnn.py:353`); that
      page defaults to 2×16.
- [ ] NN takeaway talks about overfitting, which barely happens there (60k images, tiny net): point to the
      Overfitting page. NN always applies an undocumented L2 penalty (`dl-nn_mnist.py:112`).
- [ ] Fashion toggle help hard-codes "30%" / "3 epochs" although Advanced mode changes them.
- [ ] Tree "70% / 30%" (split is a slider, `sml-tree.py:163`); SVM "perfect boundary / highest accuracy"
      (`sml-svm.py:95, 355`); log-reg class-weight explanation (`:137`) and hard-coded "degree 6 doesn't beat the line"
      takeaway; PCA "7 numbers" and fixed PC1 caption although features/roles can change.
- [ ] Transfer: hard-coded `80` photos and "150 test photos" (`dl-transfer.py:289, 333`).
- [ ] LinReg: Targets is derived from Rec, so R² ≈ 0.9 is by construction: add a caption.

### 5.3 Connections between pages
- [ ] **Almost no page links to another** (only Baseline → Leaderboard → CV). Add a `next_steps()` helper in `ui.py`
      that reads `LEARNING_PATHS` (move it from `start.py` into a shared module) and renders "← Previous / Next →" plus
      2–3 related links above `takeaway()`. Related links to add: Tree → Forest, KMeans ↔ GMM/DBSCAN/Hierarchical,
      PCA ↔ clustering, LogReg ↔ Gradient Descent, KNN/SVM scaling → KNN, CNN "augmentation" → Overfitting,
      every page → its dataset on the Data page, TS pages → Baselines/Leaderboard.
- [ ] **Navigation vs homepage:** section order differs (sidebar UML, SML, TS, DL vs homepage TS, DL, UML, SML);
      SVM/LogReg order differs; titles "DecisionTree" / "LogisticRegression" vs "Decision Tree" / "Logistic
      Regression"; Leaderboard says "go to CV next" while the homepage lists CV first. Generate the sidebar from the
      same `LEARNING_PATHS` so they can't drift. ❓ Decide the recommended section order (proposal: Supervised →
      Unsupervised → Deep Learning → Time Series, since Linear Regression is the gentlest start).
- [ ] Icons: KMeans uses `:material/home:`; `account_tree` is used by Tree and Hierarchical.

### 5.4 Shared conventions (one look per section)
- [ ] **One accent per section** (today random per page): e.g. SML green, UML purple, TS amber, DL blue.
- [ ] **One page skeleton:** `st.title("<emoji> <Topic>: <subtitle>")` → `page_intro` → `preset_buttons` ("Try this")
      → numbered `st.header("Step N: …")` sections → `next_steps` → `takeaway`. Today: old "X NFL Playground"
      titles (KMeans, DBSCAN, GMM, Tree, LogReg, SVM, NN), TS pages without `st.title` (Baseline, ETS, SARIMA, Prophet,
      ML), Steps as headers/subheaders/expanders/`####` depending on the page.
- [ ] Unique emojis per page (🧠 GMM & NN, 🌲 Forest & Hierarchical).
- [ ] **No inline CSS/HTML left:** NN's own `<style>` block (move to `apply_base_css("blue")`, add `metric_card`
      KPIs), SARIMA summary box (`st.code`), Baseline `explanation-box`, Prophet's `display_metric_card`,
      tree `.rules-container`, log-reg `.coef-container`, `<small>` in transfer, `st.markdown("<br>")` spacers.
- [ ] **Presets everywhere:** missing on all TS pages except Prophet (SARIMA AR/ARIMA/SARIMA, ETS SES/Holt/HW,
      Baseline Naive vs Seasonal Naive, CV Naive vs Seasonal Naive). Advanced mode missing on CV and Leaderboard.
      UML pages + PCA/Hierarchical still call `select_roles()` without a key, so their presets can't set roles.
- [ ] **Time series:** one default setup (Weekly, 52-week test year, validation on) on every page, plus a
      "vs. Seasonal Naive" ΔMAE card everywhere; Prophet MAE is daily and not comparable (add Weekly or explain);
      SARIMA forecast slider defaults to 2 years (others 1). One colour map for actual / train / test / forecast
      and one `ts.forecast_chart()` instead of three copy-pasted chart builders (Baseline, SARIMA, Prophet).
- [ ] **UML/SML:** one test-point marker (triangle vs diamond today), one cluster palette (`CLUSTER_COLORS` in
      `ml.py`; four different ones today), axis titles "Rushing yards" everywhere, rounded tooltips, a shared
      "Peek: the real roles" chart (copied in KMeans/DBSCAN/GMM), `FEATURES` from `ml.py` (redefined in 3 pages),
      `cluster_match_section` in Hierarchical.
- [ ] **DL:** shared `compile_classifier()` and `cached_extractor()` in `dl.py` (4 and 2 copies today), one
      array→image helper, `shift_image` instead of hand-rolled shifts.
- [ ] **Glossary:** 36 terms are defined but never shown. Wire them in via `term()` (e.g. dropout/l2/augmentation/
      early_stopping on the Fashion toggles; convolution/feature_map/pooling on CNN; weight/bias/gradient/
      cross_entropy on Gradient Descent; mae/rmse/mape, trend, d, expanding/sliding window on TS pages;
      transfer_learning/pretrained/frozen/embedding/head on Transfer). Give `metric_card()` a `help` parameter.
- [ ] **Spelling:** British throughout (fix "Regularization", "penalizes", "minimize", "Stabilizes",
      "Visualization").
- [ ] **NN page performance:** every idle rerun back-projects every neuron twice and encodes two PNGs per node; cache
      per model/epoch. Its "feature map" (linear back-projection) clashes with the CNN meaning: rename.

## Phase 6: Proposed new pages

Rated by teaching value / effort (all small numpy/sklearn unless noted). ⭐ = recommended next.

- [ ] ⭐ **Activation functions & non-linearity** (DL, between Gradient Descent and Neural Network): XOR/circles with
      0 vs. 1 hidden layer, ReLU/sigmoid/tanh and their derivatives, vanishing gradients. High / low.
- [ ] ⭐ **Regularisation: Ridge & Lasso** (SML, after Linear Regression): coefficient paths, Lasso drops *Games*.
      High / low.
- [ ] ⭐ **ROC curve & decision threshold** (SML): binary task (e.g. RB vs WR), precision/recall trade-off. High / low.
- [ ] ⭐ **Decomposition & stationarity** (TS, before ARIMA): trend/season/residual, live differencing; lifts the
      SARIMA diagnostics into a beginner page. High / medium.
- [ ] **Cross-validation & grid search for classification** (SML): k-fold, C×γ / depth heatmap. High / medium.
- [ ] **Bias-variance & learning curves** (SML): score vs. training size for simple vs. complex models. High / medium.
- [ ] **Backprop visualised** (DL): 2-2-1 net, forward values and gradients on every edge. High / medium.
- [ ] **Embeddings** (DL): small precomputed vectors (<5 MB), 2-D map, nearest neighbours, analogies. High / low-medium.
- [ ] **Prediction intervals** (TS): why point forecasts mislead, interval coverage. Medium-high / medium.
- [ ] **Autoencoder on MNIST** (DL): 2-D latent space, reconstructions, denoising. Medium-high / medium (reuses the
      MNIST cache).
- [ ] **Naive Bayes** (SML, links to GMM), **Anomaly detection** (UML: Isolation Forest vs. DBSCAN noise),
      **t-SNE vs. PCA** (UML), **Feature engineering & pipelines** (SML, incl. a leakage demo), **Optimiser
      comparison** (SGD/momentum/Adam on the Gradient Descent loss surface). Medium / low-medium.
- [ ] Generative models (VAE latent grid with precomputed weights): high wow factor, high effort and memory risk.

