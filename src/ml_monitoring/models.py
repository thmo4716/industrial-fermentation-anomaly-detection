"""Training-only estimators, causal windows and higher-is-more-anomalous scores."""
import importlib.util
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning

ALGORITHMS = {"isolation_forest", "one_class_svm", "dense_autoencoder", "lstm_autoencoder"}
FORBIDDEN = {"batch", "tick", "time_hr", "split", "group", "fault_active", "fault_batch",
             "control", "pat", "batch_reference", "split_A", "split_B"}


def balanced_indices(batches, cap, seed):
    """Sample without replacement: round-robin quotas, then random within batch.

    No batch receives a second row until every nonempty batch can receive one;
    insufficient batches redistribute their unused quotas. Sort selected indices
    for reproducible audit. A batch with no eligible data is an error in fitting.
    """
    batches = np.asarray(batches)
    if batches.ndim != 1 or len(batches) == 0 or cap < 1:
        raise ValueError("No eligible training observations or invalid cap")
    if cap >= len(batches):
        return np.arange(len(batches))
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(batches == b) for b in np.unique(batches)]
    if cap < len(groups):
        raise ValueError("Training cap must allow at least one example per batch")
    quotas = np.zeros(len(groups), dtype=int)
    remaining = int(cap)
    while remaining:
        available = np.flatnonzero(quotas < np.array([len(g) for g in groups]))
        if not len(available):
            break
        # Allocate in random reproducible order if remaining < group count.
        step = min(remaining, len(available))
        take = rng.permutation(available)[:step]
        quotas[take] += 1
        remaining -= step
    return np.sort(np.concatenate([rng.choice(g, q, replace=False) for g, q in zip(groups, quotas)]))


def causal_windows(x, batch, tick, length):
    """Return complete trailing windows and their endpoint row positions.

    Every window belongs to a single batch, has consecutive ticks, contains
    only finite values, and ends at the current row (no look-ahead).
    """
    x = np.asarray(x)
    batch, tick = np.asarray(batch), np.asarray(tick)
    if x.ndim != 2 or len(x) != len(batch) or len(x) != len(tick):
        raise ValueError("Window input shape mismatch")
    if int(length) != length or length < 2:
        raise ValueError("window_samples must be an integer >= 2")
    length = int(length)
    if not len(x):
        return np.empty((0, length, x.shape[1]), dtype=np.float32), np.empty(0, dtype=int)
    edges = np.r_[0, np.flatnonzero((batch[1:] != batch[:-1]) | (tick[1:] != tick[:-1]+1))+1, len(x)]
    windows, ends = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi-lo < length:
            continue
        w = np.lib.stride_tricks.sliding_window_view(x[lo:hi], length, axis=0).transpose(0, 2, 1)
        good = np.isfinite(w).all(axis=(1, 2))
        if good.any():
            windows.append(w[good].astype(np.float32))
            ends.append(np.arange(lo+length-1, hi)[good])
    if not windows:
        return np.empty((0, length, x.shape[1]), dtype=np.float32), np.empty(0, dtype=int)
    return np.concatenate(windows), np.concatenate(ends)


def prepare(frame, features, center, scale, algorithm, window_samples=None):
    a = frame[features].to_numpy(dtype=float)
    x = (a - np.asarray(center)) / np.asarray(scale)
    if algorithm == "lstm_autoencoder":
        return causal_windows(x, frame.batch, frame.tick, window_samples)
    valid = np.isfinite(x).all(axis=1)
    return x[valid], np.flatnonzero(valid)


def tensorflow_module():
    if importlib.util.find_spec("tensorflow") is None:
        raise ImportError("Install requirements-phase4-lstm.txt before enabling the optional LSTM.")
    import tensorflow as tf
    return tf


def fit_detector(train, features, algorithm, cfg, batch_model=False):
    """Fit strictly normal training rows, preserve explicit frozen whitelist."""
    if algorithm not in ALGORITHMS or (batch_model and algorithm in {"dense_autoencoder", "lstm_autoencoder"}):
        raise ValueError("Unsupported detector/block combination")
    if train.empty or not train.split.eq("train").all() or train.fault_batch.ne(0).any():
        raise ValueError("Detector may fit only normal train batches")
    if len(features) != len(set(features)) or not features or set(features) & FORBIDDEN:
        raise ValueError("Invalid predictor whitelist")
    raw = train[features].to_numpy(dtype=float)
    complete = np.isfinite(raw).all(axis=1)
    if complete.sum() < 3:
        raise ValueError("Fewer than 3 complete training rows")
    center, scale = raw[complete].mean(axis=0), raw[complete].std(axis=0, ddof=0)
    if not np.isfinite(scale).all() or (scale <= 1e-12).any():
        raise ValueError("Frozen whitelist has non-varying training features; inspect Phase 3")
    settings = cfg[algorithm]
    window = int(settings["window_samples"]) if algorithm == "lstm_autoencoder" else None
    values, ends = prepare(train, features, center, scale, algorithm, window)
    ids = train.batch.to_numpy()[ends]
    if set(ids) != set(train.batch):
        raise ValueError("At least one training batch has no eligible rows/windows")
    chosen = balanced_indices(ids, len(ids) if batch_model else settings["max_train_rows"], cfg["seed"])
    x = values[chosen]
    if len(x) < 3:
        raise ValueError("Insufficient sampled training observations")
    seed = int(cfg["seed"])
    history = []
    if algorithm == "isolation_forest":
        estimator = IsolationForest(n_estimators=settings["n_estimators"], max_samples=min(settings["max_samples"], len(x)),
                                    contamination="auto", random_state=seed, n_jobs=cfg["threads"])
        estimator.fit(x)
    elif algorithm == "one_class_svm":
        estimator = OneClassSVM(kernel="rbf", nu=settings["nu"], gamma=settings["gamma"],
                               cache_size=settings["cache_size_mb"], max_iter=-1)
        estimator.fit(x)
        if estimator.fit_status_ != 0:
            raise RuntimeError("One-Class SVM did not converge")
    elif algorithm == "dense_autoencoder":
        bottleneck = min(settings["bottleneck"], len(features)-1)
        if bottleneck < 1:
            raise ValueError("Autoencoder needs >=2 inputs")
        width = settings["hidden_width"]
        estimator = MLPRegressor(hidden_layer_sizes=(width, bottleneck, width), activation="relu",
                                 solver="adam", alpha=settings["alpha"], random_state=seed,
                                 learning_rate_init=settings["learning_rate"],
                                 batch_size=min(settings["batch_size"], len(x)),
                                 max_iter=settings["epochs"], early_stopping=False,
                                 n_iter_no_change=settings["epochs"]+1, tol=0.)
        # Fixed epoch budget; no row-random early stopping or held-out data.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            estimator.fit(x, x)
        history = list(map(float, estimator.loss_curve_))
    else:
        tf = tensorflow_module()
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except (AttributeError, RuntimeError):
            pass
        h = min(int(settings["hidden_units"]), len(features)-1)
        if h < 1:
            raise ValueError("LSTM needs >=2 inputs")
        estimator = tf.keras.Sequential([
            tf.keras.Input(shape=(window, len(features))),
            tf.keras.layers.LSTM(h),
            tf.keras.layers.RepeatVector(window),
            tf.keras.layers.LSTM(h, return_sequences=True),
            tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(len(features)))
        ])
        estimator.compile(optimizer=tf.keras.optimizers.Adam(settings["learning_rate"]), loss="mse")
        fit = estimator.fit(x, x, epochs=settings["epochs"], batch_size=settings["batch_size"], shuffle=True, verbose=0)
        history = list(map(float, fit.history["loss"]))
    if history and not np.isfinite(history).all():
        raise RuntimeError("Non-finite reconstruction training loss")
    metadata = {"algorithm": algorithm, "features": list(features), "center": center.tolist(),
                "scale": scale.tolist(), "fit_batches": sorted(map(int, set(train.batch))),
                "complete_training_rows": int(complete.sum()), "eligible_training_examples": len(values),
                "sampled_training_examples": len(chosen),
                "sampled_by_batch": {str(int(b)): int((ids[chosen] == b).sum()) for b in np.unique(ids)},
                "window_samples": window, "training_loss": history, "settings": settings,
                "seed": seed, "batch_model": batch_model,
                "score_definition": {"isolation_forest": "negative sklearn score_samples",
                    "one_class_svm": "1 - RBF score_samples / sum(dual_coef); higher is less similar",
                    "dense_autoencoder": "mean squared standardized reconstruction error",
                    "lstm_autoencoder": "last timestamp mean squared standardized reconstruction error"}[algorithm]}
    return estimator, metadata


def score_detector(frame, estimator, model, chunk_size=8192):
    """Score complete rows/windows. Return NaN for unsupported observations."""
    features = model["features"]
    algorithm = model["algorithm"]
    x, pos = prepare(frame, features, model["center"], model["scale"], algorithm, model["window_samples"])
    scores = np.full(len(frame), np.nan, dtype=float)
    reconstruction = algorithm in {"dense_autoencoder", "lstm_autoencoder"}
    contributions = np.full((len(frame), len(features)), np.nan) if reconstruction else None
    for start in range(0, len(x), chunk_size):
        xx, loc = x[start:start+chunk_size], pos[start:start+chunk_size]
        if algorithm == "isolation_forest":
            val = -estimator.score_samples(xx)
        elif algorithm == "one_class_svm":
            # RBF kernel values are in [0,1] and dual weights are positive.
            # A positive monotone orientation avoids clipping negative decision scores.
            weight = float(np.asarray(estimator.dual_coef_).sum())
            if weight <= 0:
                raise RuntimeError("Invalid OCSVM support weights")
            val = np.clip(1. - estimator.score_samples(xx)/weight, 0., 1.)
        else:
            if algorithm == "lstm_autoencoder":
                pred = np.asarray(estimator(xx, training=False))[:, -1, :]
                target = xx[:, -1, :]
            else:
                pred = estimator.predict(xx)
                target = xx
            parts = (target-pred)**2 / len(features)
            val = parts.sum(axis=1)
            contributions[loc] = parts
        if not np.isfinite(val).all():
            raise RuntimeError("Model produced non-finite anomaly scores")
        scores[loc] = val
    out = pd.DataFrame({"anomaly_score": scores}, index=frame.index)
    contrib = {"anomaly_score": pd.DataFrame(contributions, index=frame.index, columns=features)} if reconstruction else {}
    return out, contrib
