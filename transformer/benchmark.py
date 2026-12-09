"""Patient-held-out tissue classification and conditional modality reconstruction."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

K = 6
WIDTH = 32
SEED = 1409
N_GENES = 64


class AttentionBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))

    def forward(self, x, neighbors):
        z = self.norm1(x)
        near = z[neighbors]
        x = x + self.attn(z[:, None, :], near, near, need_weights=False)[0][:, 0, :]
        return x + self.ff(self.norm2(x))


class Network(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.start = nn.Linear(inputs, WIDTH)
        self.blocks = nn.ModuleList([AttentionBlock(WIDTH), AttentionBlock(WIDTH)])
        self.head = nn.Linear(WIDTH, outputs)

    def forward(self, x, edges):
        z = self.start(x)
        for block in self.blocks:
            z = block(z, edges)
        return self.head(z)


def neighborhood(xy, mode, rng):
    n = len(xy)
    ids = np.arange(n)
    if mode == "pointwise":
        return ids[:, None]
    if n <= K or len(np.unique(xy, axis=0)) != n:
        raise ValueError("Expected unique grid points and enough nodes per section.")
    edges = cKDTree(xy).query(xy, k=K + 1)[1]
    if not np.array_equal(edges[:, 0], ids):
        raise ValueError("Spatial graph is missing self as nearest node.")
    if mode == "shuffled":
        order = rng.permutation(n)
        edges = order[edges[np.argsort(order)]]
    return edges


def features(x, rgb, xy, mode):
    if mode == "expression":
        return x
    if mode == "image":
        return rgb
    if mode == "geometry":
        return xy
    if mode == "joint":
        return np.column_stack((x, rgb))
    raise ValueError(mode)


def fit_network(train_data, evaluation, task, epochs, seed):
    torch.manual_seed(seed)
    converted = [(torch.tensor(x, dtype=torch.float32), torch.tensor(e, dtype=torch.long),
                  torch.tensor(y, dtype=torch.float32)) for x, e, y in train_data]
    d = converted[0][2].shape[1]
    model = Network(converted[0][0].shape[1], d if task == "binary" else d * 2)
    optimiser = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    for _ in range(epochs):
        optimiser.zero_grad()
        for x, edge, target in converted:
            output = model(x, edge)
            if task == "binary":
                loss = nn.functional.binary_cross_entropy_with_logits(output, target)
            else:
                mean, logs = output.chunk(2, dim=1)
                logs = logs.clamp(-2.5, 2.5)
                loss = ((target - mean).square() * torch.exp(-2 * logs) / 2 + logs).mean()
            (loss / len(converted)).backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5)
        optimiser.step()
    test, neighbors = evaluation
    with torch.no_grad():
        result = model(torch.tensor(test, dtype=torch.float32), torch.tensor(neighbors, dtype=torch.long))
        if task == "binary":
            return result.sigmoid().numpy()[:, 0]
        mean, log_scale = result.chunk(2, dim=1)
        return mean.numpy(), log_scale.clamp(-2.5, 2.5).exp().numpy()


def binary_metrics(truth, pred):
    return {"auroc": roc_auc_score(truth, pred), "average_precision": average_precision_score(truth, pred)}


def reconstruction_metrics(truth, mean, sd):
    error = truth - mean
    centered_truth = truth - truth.mean(axis=0)
    centered_mean = mean - mean.mean(axis=0)
    denom = np.sqrt((centered_truth**2).sum(axis=0) * (centered_mean**2).sum(axis=0))
    valid = (denom > 1e-10) & (np.ptp(mean, axis=0) > 1e-10)
    corr = (centered_truth * centered_mean).sum(axis=0)[valid] / denom[valid]
    return {"rmse": np.sqrt(np.mean(error**2)), "mean_feature_pearson": corr.mean() if len(corr) else np.nan,
            "gaussian_nll": np.mean(.5 * np.log(2 * np.pi) + np.log(sd) + .5 * (error / sd)**2),
            "coverage_90": np.mean(np.abs(error) <= 1.644854 * sd)}


def fold_data(dataset, held):
    training = [part for part in dataset if part["patient"] != held]
    testing, = [part for part in dataset if part["patient"] == held]
    expr = np.concatenate([part["x"] for part in training])
    # Choose genes by variability in training patients only.
    selected = np.argsort(-expr.var(axis=0), kind="stable")[:N_GENES]
    scalers = {key: StandardScaler().fit(np.concatenate([p[key] for p in training]))
               for key in ["rgb", "xy"]}
    scalers["x"] = StandardScaler().fit(expr[:, selected])

    def transform(part):
        p = dict(part)
        for key, scaler in scalers.items():
            x = p[key][:, selected] if key == "x" else p[key]
            p[key] = scaler.transform(x)
        return p

    return [transform(p) for p in training], transform(testing)


def evaluate(dataset, epochs, output, endpoint):
    scores, recon, predictions = [], [], []
    patients = sorted({part["patient"] for part in dataset})
    if len(patients) < 3 or len(dataset) != len(patients):
        raise ValueError("The exploratory benchmark needs at least three annotated patients.")
    for i, held in enumerate(patients):
        train, test = fold_data(dataset, held)
        truth = test["label"]
        ytrain = np.concatenate([p["label"] for p in train])
        seed = SEED + i
        modes = {mode: [neighborhood(p["grid"], mode, np.random.default_rng(seed + j))
                        for j, p in enumerate(train + [test])]
                 for mode in ["spatial", "shuffled", "pointwise"]}

        def vector(p, modality):
            return features(p["x"], p["rgb"], p["xy"], modality)

        def collect(model, modality, pred):
            scores.append({"patient": held, "section": test["section"], "model": model,
                           "modalities": modality, "regions": len(truth), "positive": int(truth.sum()),
                           **binary_metrics(truth, pred)})
            if modality == "joint":
                predictions.extend({"patient": held, "spot": s, "model": model,
                                    "label": t, "probability": v}
                                   for s, t, v in zip(test["spot"], truth, pred))

        for modality in ["expression", "image", "geometry", "joint"]:
            xtrain = np.concatenate([vector(p, modality) for p in train])
            xtest = vector(test, modality)
            model = LogisticRegression(max_iter=500).fit(xtrain, ytrain)
            collect("logistic", modality, model.predict_proba(xtest)[:, 1])
            if modality == "geometry":
                continue
            for graph in (["spatial", "shuffled", "pointwise"] if modality == "joint" else ["spatial"]):
                edge = modes[graph]
                pairs = [(vector(p, modality), e, p["label"][:, None]) for p, e in zip(train, edge)]
                pred = fit_network(pairs, (xtest, edge[-1]), "binary", epochs, seed)
                collect(graph, modality, pred)

        for source, target in ([("rgb", "x"), ("x", "rgb")] if endpoint == "carcinoma" else []):
            xtrain = np.concatenate([p[source] for p in train])
            y = np.concatenate([p[target] for p in train])
            xtest = test[source]
            real = test[target]
            mean = np.broadcast_to(y.mean(axis=0), real.shape)
            sd = np.maximum(y.std(axis=0), .05)
            rows = [("training_mean", mean, sd)]
            ridge = Ridge(alpha=10).fit(xtrain, y)
            rows.append(("ridge", ridge.predict(xtest), np.maximum((y-ridge.predict(xtrain)).std(axis=0), .05)))
            for graph, edge in modes.items():
                pairs = [(p[source], e, p[target]) for p, e in zip(train, edge)]
                mean, scale = fit_network(pairs, (xtest, edge[-1]), "continuous", epochs, seed)
                rows.append((graph, mean, scale))
            for name, mean, sd in rows:
                recon.append({"patient": held, "masked": "expression" if target == "x" else "image",
                              "model": name, **reconstruction_metrics(real, mean, sd)})
        print(f"Verified held-out patient {held} with {len(truth)} spots", flush=True)

    output.mkdir(exist_ok=True, parents=True)
    metrics, work = pd.DataFrame(scores), pd.DataFrame(recon)
    tables = [(metrics, f"{endpoint}_classification_by_patient.csv"),
              (pd.DataFrame(predictions), f"{endpoint}_joint_heldout_scores.csv")]
    if len(work):
        tables.append((work, "masked_reconstruction_by_patient.csv"))
    for table, filename in tables:
        table.to_csv(output / filename, index=False, float_format="%.8g")
    print(metrics.groupby(["model", "modalities"])[["auroc", "average_precision"]].mean().round(3))
    if len(work):
        print(work.groupby(["masked", "model"])[["rmse", "mean_feature_pearson", "coverage_90"]].mean().round(3))


def load_data(path, endpoint):
    rest = []
    with np.load(path, allow_pickle=False) as arrays:
        for section, patient in zip(arrays["sections"], arrays["patients"], strict=True):
            labels = arrays[f"{section}_annotation"]
            invasive = labels == "invasive cancer"
            in_situ = labels == "cancer in situ"
            eligible = invasive | in_situ if endpoint == "invasion" else np.ones(len(labels), dtype=bool)
            truth = invasive if endpoint == "invasion" else invasive | in_situ
            if len(np.unique(truth[eligible])) != 2:
                continue
            part = {key: arrays[f"{section}_{key}"][eligible]
                    for key in ["x", "rgb", "xy", "grid", "spot"]}
            rest.append(part | {"label": truth[eligible].astype(int), "section": str(section),
                                "patient": str(patient)})
    return rest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("--endpoint", choices=["carcinoma", "invasion"], default="carcinoma")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "results/transformer")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evaluate(load_data(args.features, args.endpoint), args.epochs, args.output, args.endpoint)
