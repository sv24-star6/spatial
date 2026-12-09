"""Hold out each tissue section and compare tabular and graph classifiers."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
SEEDS = (11, 31, 47, 67, 89)
K = 3


def neighbors(xy):
    distance = cdist(xy, xy)
    np.fill_diagonal(distance, np.inf)
    return np.argsort(distance, axis=1, kind="stable")[:, :K]


def aggregate(x, neighbor_ids):
    return np.concatenate([x, x[neighbor_ids].mean(axis=1)], axis=1)


def neural_probabilities(x_train, y, x_test, train_graph=None, test_graph=None, shuffle=False):
    probabilities = []
    for seed in SEEDS:
        if shuffle:
            rng = np.random.default_rng(seed)
            train_graph = random_neighbors(len(x_train), rng)
            test_graph = random_neighbors(len(x_test), rng)
        training = aggregate(x_train, train_graph) if train_graph is not None else np.tile(x_train, 2)
        testing = aggregate(x_test, test_graph) if test_graph is not None else np.tile(x_test, 2)
        model = MLPClassifier(hidden_layer_sizes=(8,), solver="lbfgs", alpha=1,
                              max_iter=1500, random_state=seed)
        probabilities.append(model.fit(training, y).predict_proba(testing)[:, 1])
    return np.mean(probabilities, axis=0)


def random_neighbors(n, rng):
    return np.asarray([rng.choice(np.delete(np.arange(n), i), size=K, replace=False)
                       for i in range(n)])


def probability_models(train, test, genes):
    y = train.histology.eq("Invasive").astype(int).to_numpy()
    geometry = ["x_relative", "y_relative", "area_relative", "log_nuclei"]
    scale = StandardScaler().fit(train[genes])
    x_train, x_test = scale.transform(train[genes]), scale.transform(test[genes])
    geometry_scaler = StandardScaler().fit(train[geometry])
    g_train, g_test = geometry_scaler.transform(train[geometry]), geometry_scaler.transform(test[geometry])
    graph_train = neighbors(train[["x", "y"]].to_numpy())
    graph_test = neighbors(test[["x", "y"]].to_numpy())
    return {
        "Training prevalence": np.full(len(test), y.mean()),
        "Coordinates only": LogisticRegression().fit(g_train[:, :2], y).predict_proba(g_test[:, :2])[:, 1],
        "Area + nuclei count": LogisticRegression().fit(g_train[:, 2:], y).predict_proba(g_test[:, 2:])[:, 1],
        "Geometry + nuclei count": LogisticRegression().fit(g_train, y).predict_proba(g_test)[:, 1],
        "Expression logistic": LogisticRegression().fit(x_train, y).predict_proba(x_test)[:, 1],
        "Expression neural": neural_probabilities(x_train, y, x_test),
        "Spatial graph neural": neural_probabilities(x_train, y, x_test, graph_train, graph_test),
        "Shuffled graph neural": neural_probabilities(x_train, y, x_test, shuffle=True),
    }


def evaluate(regions):
    regions = regions.assign(log_nuclei=np.log1p(regions["n_nucl"]))
    genes = list(regions.filter(like="iss_").columns)
    metrics, scores = [], []
    for section in regions.section.unique():
        train = regions[regions.section.ne(section)]
        test = regions[regions.section.eq(section)]
        actual = test.histology.eq("Invasive").astype(int).to_numpy()
        for model, p in probability_models(train, test, genes).items():
            metrics.append({"held_out_section": section, "model": model,
                            "regions": len(test), "invasive": int(actual.sum()),
                            "auroc": roc_auc_score(actual, p),
                            "average_precision": average_precision_score(actual, p),
                            "balanced_accuracy": balanced_accuracy_score(actual, p >= 0.5)})
            scores.extend({"held_out_section": section, "region": region, "model": model,
                           "invasive": truth, "probability": prediction}
                          for region, truth, prediction in zip(test.region, actual, p))
    return pd.DataFrame(metrics), pd.DataFrame(scores)


def spatial_figure(regions, metrics, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.7), layout="constrained")
    color = {"DCIS": "#ba6332", "Invasive": "#226d86"}
    markers = {1: "v", 2: "s", 4: "o", 5: "^"}
    for (section, local), ax in zip(regions.groupby("section"), axes[:2]):
        xy = local[["x", "y"]].to_numpy() / 1000
        graph = neighbors(xy)
        edges = {tuple(sorted((i, j))) for i, row in enumerate(graph) for j in row}
        for i, j in sorted(edges):
            ax.plot(xy[[i, j], 0], xy[[i, j], 1], color="#cad4d9", lw=0.65, zorder=0)
        for (histology, clone), group in local.groupby(["histology", "clone"]):
            ax.scatter(group.x / 1000, group.y / 1000, color=color[histology],
                       marker=markers[clone], label=f"{histology}, clone {clone}", s=40,
                       edgecolor="white", linewidth=0.4)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set(title=section, xlabel="X (thousand pixels)", ylabel="Y (thousand pixels)")
        ax.legend(fontsize=7, frameon=False, loc="best")
    ax = axes[2]
    pivot = metrics.pivot(index="model", columns="held_out_section", values="auroc").drop(
        index="Training prevalence")
    order = ["Coordinates only", "Area + nuclei count", "Geometry + nuclei count",
             "Expression logistic", "Expression neural", "Spatial graph neural", "Shuffled graph neural"]
    for offset, (section, column) in zip((-0.13, 0.13), pivot.items()):
        y = np.arange(len(order)) + offset
        ax.scatter(column.reindex(order), y, label=section, s=43)
    ax.axvline(0.5, color="#96a4aa", linestyle="--", lw=1)
    ax.set_yticks(np.arange(len(order)), order)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.04), xlabel="Held-out AUROC", title="Section transfer")
    ax.legend(fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Breast cancer regions linked by a spatial graph", fontsize=15)
    fig.savefig(output / "spatial_graph_benchmark.png", dpi=190)
    plt.close(fig)


def immune_summary(immune):
    fractions = [column for column in immune if column.endswith("_fraction")]
    return immune.groupby(["section", "clone"]).agg(
        regions=("region", "size"),
        regions_with_immune_cells=("total_labelled_immune", lambda v: (v > 0).sum()),
        **{column: (column, "median") for column in fractions},
    ).reset_index()


def run(data, output):
    output.mkdir(parents=True, exist_ok=True)
    spatial = pd.read_csv(data / "spatial_regions.csv", dtype={"region": str})
    immune = pd.read_csv(data / "clone_immune_regions.csv", dtype={"region": str})
    metrics, scores = evaluate(spatial)
    metrics.to_csv(output / "section_metrics.csv", index=False, float_format="%.8g")
    scores.to_csv(output / "held_out_region_scores.csv", index=False, float_format="%.8g")
    immune_summary(immune).to_csv(output / "clone_immune_summary.csv", index=False, float_format="%.8g")
    spatial.groupby(["section", "clone", "histology"]).size().rename("regions").reset_index().to_csv(
        output / "region_audit.csv", index=False)
    spatial_figure(spatial, metrics, output)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    print(run(args.data, args.output).round(3).to_string(index=False))
