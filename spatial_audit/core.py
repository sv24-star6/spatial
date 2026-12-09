"""Grouped tissue classification with matched geometry controls."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

KEYS = ["patient", "section", "spot"]
COORDS = ["x", "y"]


def check_input(data):
    required = {*KEYS, *COORDS, "label"}
    if not required.issubset(data):
        raise ValueError(f"Missing columns: {sorted(required - set(data))}.")
    if data.empty or data[KEYS].isna().any().any() or data.duplicated(KEYS).any():
        raise ValueError("Provide nonempty, unique patient/section/spot keys.")
    if not data.groupby("section").patient.nunique().eq(1).all():
        raise ValueError("Section IDs must be unique across patients.")
    if set(data.label.unique()) != {0, 1}:
        raise ValueError("Labels must contain the binary values 0 and 1.")
    prefixes = {"expression": "expr_", "image": "img_", "geometry": "geom_"}
    features = {modality: sorted(c for c in data if c.startswith(prefix))
                for modality, prefix in prefixes.items()}
    columns = COORDS + sum(features.values(), [])
    for column in columns:
        if not pd.api.types.is_numeric_dtype(data[column]):
            data[column] = pd.to_numeric(data[column], errors="raise")
    if not np.isfinite(data[columns]).all().all():
        raise ValueError("Coordinates and feature values must be finite.")
    if not features["expression"] or not features["image"] or not features["geometry"]:
        raise ValueError("Provide expr_, img_, and geom_ features for the requested comparisons.")
    return features


def graph_features(data, x, neighbors, seed, shuffle):
    pooled = np.empty_like(x)
    rng = np.random.default_rng(seed)
    for inds in data.groupby("section", sort=False).indices.values():
        points = data.iloc[inds][COORDS].to_numpy()
        k = min(neighbors, len(inds) - 1)
        if not k:
            pooled[inds] = x[inds]
            continue
        _, candidates = cKDTree(points).query(points, k=k + 1)
        edges = np.asarray([row[row != i][:k] for i, row in enumerate(candidates)])
        if shuffle:
            order = rng.permutation(len(inds))
            edges = order[edges[np.argsort(order)]]
        pooled[inds] = x[inds[edges]].mean(axis=1)
    return np.column_stack([x, pooled])


def common_support(labels, geometry, cutpoints):
    """Equalise the two labels within test strata defined by training medians."""
    strata = (geometry > cutpoints).astype(int)
    _, strata = np.unique(strata, axis=0, return_inverse=True)
    weights = np.zeros(len(labels), dtype=float)
    for level in np.unique(strata):
        left = (strata == level) & (labels == 0)
        right = (strata == level) & (labels == 1)
        overlap = min(left.sum(), right.sum())
        if overlap:
            weights[left] = overlap / left.sum()
            weights[right] = overlap / right.sum()
    return weights


def metric(labels, p, weights):
    return (roc_auc_score(labels, p, sample_weight=weights),
            average_precision_score(labels, p, sample_weight=weights))


def run_benchmark(data, split, seed, neighbors, max_features, sensitivity):
    features = check_input(data)
    if not set(sensitivity).issubset(features["geometry"]):
        raise ValueError("Sensitivity columns must be geom_ features in the input.")
    if len(sensitivity) > 3:
        raise ValueError("Use at most three prespecified sensitivity covariates.")
    groups = sorted(data[split].unique())
    if len(groups) < 2:
        raise ValueError(f"At least two distinct {split} IDs are required.")
    results, predictions, folds = [], [], []
    for index, held in enumerate(groups):
        train = data[data[split].ne(held)]
        test = data[data[split].eq(held)]
        ytrain, ytest = train.label.to_numpy(), test.label.to_numpy()
        fold = {"held_out": held, "training_groups": [str(g) for g in groups if g != held],
                "train_rows": len(train), "test_rows": len(test)}
        folds.append(fold)
        if len(set(ytrain)) < 2:
            raise ValueError(f"Training data for fold {held} contain only one label.")
        model_features = {}
        for modality, columns in features.items():
            picked = (train[columns].var().sort_values(ascending=False, kind="stable")
                      .head(max_features).index.tolist())
            model_features[modality] = picked
        joint = model_features["expression"] + model_features["image"]
        weights = (common_support(ytest, test[sensitivity].to_numpy(),
                                  train[sensitivity].median().to_numpy())
                   if sensitivity else np.zeros(len(test)))
        controls = {**model_features, "joint": joint, "joint spatial": joint, "joint shuffled": joint}
        fold["features"] = controls
        for name, columns in controls.items():
            a, b = train[columns].to_numpy(), test[columns].to_numpy()
            if name in {"joint spatial", "joint shuffled"}:
                shuffle = name == "joint shuffled"
                a = graph_features(train, a, neighbors, seed + index, shuffle)
                b = graph_features(test, b, neighbors, seed + index + len(groups), shuffle)
            fit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            p = fit.fit(a, ytrain).predict_proba(b)[:, 1]
            valid = len(set(ytest)) == 2
            auroc, ap = metric(ytest, p, None) if valid else (np.nan, np.nan)
            sens_auc, sens_ap = metric(ytest, p, weights) if weights.sum() else (np.nan, np.nan)
            results.append({"held_out": held, "model": name, "spots": len(ytest),
                            "positive": int(ytest.sum()), "auroc": auroc, "average_precision": ap,
                            "overlap_spots": int((weights > 0).sum()) if sensitivity else np.nan,
                            "overlap_weight": weights.sum() if sensitivity else np.nan,
                            "overlap_auroc": sens_auc, "overlap_average_precision": sens_ap})
            prediction = test[KEYS + COORDS + ["label"]].copy()
            prediction = prediction.assign(model=name, held_out=held, probability=p,
                                           sensitivity_weight=weights if sensitivity else np.nan)
            predictions.append(prediction)
    return pd.DataFrame(results), pd.concat(predictions, ignore_index=True), folds


def alignment(data, sizes, landmarks, tolerance):
    if landmarks is not None:
        required = {*KEYS, "expected_x", "expected_y"}
        if not required.issubset(landmarks) or landmarks.duplicated(KEYS).any():
            raise ValueError("Landmarks require unique spot keys and expected_x/expected_y.")
        joined = landmarks.merge(data[KEYS + COORDS], on=KEYS, validate="one_to_one")
        if len(joined) != len(landmarks) or not np.isfinite(joined[["expected_x", "expected_y"]]).all().all():
            raise ValueError("Every landmark must match a spot and have finite reference pixels.")
    rows = []
    for section, spots in data.groupby("section"):
        width, height = sizes.get(section, (np.nan, np.nan))
        points = spots[COORDS].to_numpy()
        bounded = np.isfinite(width) and np.isfinite(height)
        outside = int(((points < 0) | (points >= [width, height])).any(axis=1).sum()) if bounded else None
        observed = joined[joined.section.eq(section)] if landmarks is not None else None
        sufficient = (observed is not None and len(observed) >= 3 and
                      np.linalg.matrix_rank(observed[["expected_x", "expected_y"]].to_numpy() -
                                            observed[["expected_x", "expected_y"]].mean().to_numpy()) == 2)
        rmse = None
        if sufficient:
            delta = observed[COORDS].to_numpy() - observed[["expected_x", "expected_y"]].to_numpy()
            rmse = float(np.sqrt((delta**2).sum(axis=1).mean()))
        rows.append({"section": section, "spots": len(spots), "out_of_bounds": outside,
                     "landmarks": len(observed) if observed is not None else 0,
                     "landmark_rmse_px": rmse,
                     "status": "flag" if outside or (rmse is not None and rmse > tolerance)
                     else "landmarks passed" if sufficient else "landmark alignment unverified"})
    return pd.DataFrame(rows)
