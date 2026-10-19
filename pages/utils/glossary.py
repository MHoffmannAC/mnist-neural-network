"""Beginner-friendly definitions used for tooltips across the playground."""

GLOSSARY = {
    # --- General ---
    "baseline": "The simplest reasonable model (e.g. 'tomorrow looks like today'). "
    "Any fancier model has to beat it to be worth using.",
    "overfitting": "The model memorises the training data, including its noise, and "
    "does worse on new data. Training score up, validation score down.",
    "underfitting": "The model is too simple to capture the pattern, so it does badly "
    "on training and validation data alike.",
    "validation": "Hiding part of the data from the model during training and using "
    "it afterwards to check how well the model works on data it has never seen.",
    # --- Time series ---
    "trend": "The long-term direction of a series, e.g. NFL interest slowly growing "
    "over the years.",
    "seasonality": "A pattern that repeats on a fixed schedule, e.g. every football "
    "season or every weekend.",
    "seasonal_period": "How many time steps one full seasonal cycle lasts: 7 for a "
    "weekly cycle in daily data, 52 for a yearly cycle in weekly data.",
    "resolution": "How finely the data is sliced in time. Weekly or monthly averages "
    "smooth out day-to-day noise and make models much faster.",
    "horizon": "How many steps into the future the model has to predict.",
    "backtest": "Pretend it is the past: train on older data, forecast the most "
    "recent part and compare the forecast with what really happened.",
    "lag": "A past value of the series. Lag 1 is the previous step, lag 7 is one week "
    "ago in daily data.",
    "p": "AR order: how many past values (lags) the model uses to predict the next one.",
    "d": "Differencing: how often we subtract the previous value to remove a trend "
    "and make the series stationary.",
    "q": "MA order: how many past forecast errors the model uses to correct itself.",
    "P": "Seasonal AR order: like p, but looks back whole seasons (e.g. same week last year).",
    "D": "Seasonal differencing: subtract the value from one season ago to remove "
    "the repeating pattern.",
    "Q": "Seasonal MA order: like q, but uses errors from one or more seasons ago.",
    "stationarity": "A series is stationary when its average and spread don't change "
    "over time. ARIMA-type models assume this.",
    "acf": "Autocorrelation: how strongly the series correlates with itself k steps "
    "earlier. Helps choose q.",
    "pacf": "Partial autocorrelation: the direct link to the value k steps earlier, "
    "with shorter lags removed. Helps choose p.",
    "aic": "Akaike Information Criterion: rewards a good fit but penalises extra "
    "parameters. Lower is better; only compare models on the same data.",
    "residual": "The error that is left over: actual value minus the model's fitted "
    "value. Good models leave residuals that look like random noise.",
    "mae": "Mean Absolute Error: the average size of the forecast errors, in the same "
    "unit as the data.",
    "rmse": "Root Mean Squared Error: like MAE but punishes large misses more strongly.",
    "mape": "Mean Absolute Percentage Error: the average error as a percentage of the "
    "actual value.",
    "cross_validation": "Repeating the backtest on many different cut-off dates to see "
    "if a model is reliably good or just got lucky once.",
    "expanding_window": "Each fold trains on all data up to the cut-off, so the "
    "training set keeps growing.",
    "sliding_window": "Each fold trains on a fixed-size window of the most recent "
    "data, which adapts faster to change.",
    "changepoint": "A moment where the trend is allowed to change direction or speed.",
    "regressor": "An extra input that helps explain the target, e.g. 'is it NFL "
    "regular season?'.",
    "holiday_effect": "A one-off bump on special days (Super Bowl, Draft) that "
    "seasonality alone can't explain.",
    "fourier_order": "How wiggly the seasonal curve may be. Higher values capture "
    "sharper peaks but can overfit.",
    # --- Neural networks ---
    "neuron": "A tiny unit that computes a weighted sum of its inputs and passes it "
    "through an activation function.",
    "hidden_layer": "A layer of neurons between input and output. More layers or "
    "neurons let the network learn more complex patterns.",
    "activation": "The non-linear function applied inside each neuron (ReLU, sigmoid, "
    "tanh). Without it, a deep network would be no better than a linear model.",
    "learning_rate": "How big a step the model takes when updating its weights. Too "
    "small: slow learning. Too large: training jumps around or diverges.",
    "epoch": "One full pass of the model over the whole training dataset.",
    "batch": "The small group of examples used for a single weight update.",
    "loss": "The number the network tries to minimise during training; it measures "
    "how wrong the predictions are.",
    "accuracy": "The share of examples that were classified correctly.",
    "softmax": "Turns the network's raw outputs into probabilities that add up to 100%.",
    "training_size": "How many labelled examples the network learns from. More data "
    "usually means better generalisation but slower training.",
    "weight": "A number the model learns that says how strongly an input pushes the "
    "prediction one way or the other.",
    "bias": "A learned constant added to the weighted sum; it shifts the decision line "
    "without turning it.",
    "gradient": "For each weight: how much the loss changes if that weight grows a "
    "little. Together these numbers point uphill, so training steps the opposite way.",
    "gradient_descent": "Repeatedly nudging all weights a small step downhill on the "
    "loss, until the loss stops shrinking.",
    "standardisation": "Rescaling each feature to mean 0 and spread 1, so all features "
    "are on the same scale and one learning rate suits every weight.",
    "cross_entropy": "The usual classification loss: small when the model is "
    "confidently right, very large when it is confidently wrong.",
    "confusion_matrix": "A table of true class vs. predicted class. The diagonal holds "
    "the correct answers; everything else shows which classes get mixed up.",
    # --- Computer vision ---
    "convolution": "Sliding a small filter over an image and computing a weighted sum "
    "at every position. The result shows where the filter's pattern appears.",
    "filter": "A small grid of learned weights (e.g. 3×3) that detects one local "
    "pattern, such as a vertical edge, anywhere in the image.",
    "feature_map": "The output of one filter: an image that is bright wherever the "
    "filter's pattern was found.",
    "pooling": "Shrinking a feature map by keeping only the strongest value in each "
    "small block (e.g. 2×2). Makes the network less sensitive to exact positions.",
    "dropout": "Randomly switching off a share of neurons in every training step, so "
    "the network can't rely on a few memorised details.",
    "l2": "A penalty on large weights added to the loss. It keeps the model simpler and "
    "less prone to overfitting.",
    "augmentation": "Training on slightly changed copies of the images (shifted, "
    "mirrored, rotated), as if we had more data.",
    "early_stopping": "Stopping training once the validation score stops improving, "
    "and keeping the best weights seen so far.",
    "transfer_learning": "Reusing a network that was already trained on a huge dataset "
    "and only training a small new part for your own task.",
    "pretrained": "A network whose weights were already learned on a large dataset "
    "(e.g. ImageNet: 1.4 million photos).",
    "frozen": "Layers whose weights are not updated during training; they act as a "
    "fixed feature extractor.",
    "embedding": "The list of numbers a network turns an input into. Similar inputs "
    "get similar embeddings.",
    "head": "The small, trainable final layers added on top of a frozen pretrained "
    "network.",
    # --- Classic machine learning ---
    "test_set": "Players the model never sees during training. Its score on them shows "
    "how well it works on new data; the training score is always too optimistic.",
    "precision": "Precision: of all players the model put into a class, the share that "
    "really belong there.",
    "recall": "Recall: of all players that really belong to a class, the share the "
    "model found.",
    "f1": "The balance of precision and recall in one number (their harmonic mean).",
    "inertia": "The total squared distance of every player to its cluster centre. "
    "Always shrinks as K grows, so look for where it stops shrinking much (the elbow).",
    "silhouette": "How much closer each player is to its own cluster than to the "
    "nearest other cluster, from -1 to 1. Higher means cleaner, better separated clusters.",
    "bic": "Bayesian Information Criterion: rewards a good fit but penalises extra "
    "parameters. Lower is better, like AIC.",
    "k_distance": "For each point, the distance to its k-th nearest neighbour. Sorted, "
    "the curve bends sharply where dense regions end, a good value for eps.",
    "eps": "DBSCAN's neighbourhood radius: points closer than eps count as neighbours.",
    "min_samples": "How many neighbours (within eps) a point needs to be a core point "
    "of a cluster.",
    "r2": "R²: the share of the target's variation the model explains. 1 = perfect, "
    "0 = no better than always predicting the average.",
    "scaling": "Putting all features on a comparable range (e.g. mean 0, spread 1). "
    "Essential for distance-based models like KNN, SVM and KMeans.",
    "knn": "K-nearest neighbours: classify a point by a majority vote of the k closest "
    "training points.",
    "ensemble": "Combining many models (e.g. hundreds of trees) so their individual "
    "mistakes cancel out.",
    "boosting": "Building models one after another, each one focusing on the mistakes "
    "of the previous ones.",
    "feature_importance": "How much each input feature contributed to the model's "
    "decisions.",
    "pca": "Principal Component Analysis: finds new axes (combinations of features) "
    "that capture as much of the data's spread as possible.",
    "explained_variance": "The share of the data's total spread that a principal "
    "component captures.",
    "dendrogram": "A tree diagram showing which points and clusters were merged, and "
    "at what distance.",
    "linkage": "How the distance between two clusters is measured: closest points "
    "(single), farthest points (complete), averages, or Ward (least added spread).",
}
