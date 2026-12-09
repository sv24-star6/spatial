"""Show patient-level performance and masked-modality reconstruction error."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(results):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    model_order = [
        ("logistic", "image", "Image logistic"), ("logistic", "joint", "Joint logistic"),
        ("pointwise", "joint", "Joint pointwise"), ("shuffled", "joint", "Joint shuffled"),
        ("spatial", "joint", "Joint spatial"), ("spatial", "image", "Image spatial"),
    ]
    for ax, endpoint, title in zip(axes[:2], ["carcinoma", "invasion"],
                                   ["Carcinoma vs other tissue", "Invasive vs in situ"]):
        scores = pd.read_csv(results / f"{endpoint}_classification_by_patient.csv")
        for i, (model, modality, _) in enumerate(model_order):
            vals = scores[(scores.model == model) & (scores.modalities == modality)].auroc.to_numpy()
            offsets = np.linspace(-.13, .13, len(vals))
            ax.scatter(vals, i+offsets, color="#5996a3", alpha=.7, s=14)
            ax.scatter(vals.mean(), i, color="#164a5c", s=31, marker="D", zorder=3)
        ax.set_yticks(range(len(model_order)), [r[2] for r in model_order])
        ax.invert_yaxis()
        ax.axvline(.5, color="#849399", linestyle="--", lw=1)
        ax.set(xlim=(0, 1.04), xlabel="Patient AUROC (diamond = mean)", title=title)
    ax = axes[2]
    errors = pd.read_csv(results / "masked_reconstruction_by_patient.csv")
    order = ["training_mean", "ridge", "pointwise", "shuffled", "spatial"]
    names = ["Training mean", "Ridge", "Pointwise", "Shuffled graph", "Spatial graph"]
    summary = errors.groupby(["masked", "model"]).rmse.mean()
    for offset, modality, color in [(-.13, "expression", "#1a697c"), (.13, "image", "#a75637")]:
        ax.scatter(summary.loc[modality].reindex(order), np.arange(len(order))+offset,
                   label=f"Masked {modality}", color=color, s=33)
    ax.set_yticks(np.arange(len(order)), names)
    ax.invert_yaxis()
    ax.set(xlabel="Mean patient RMSE", title="Masked reconstruction")
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Patient-held-out breast spatial benchmark", fontsize=15)
    fig.savefig(results / "patient_held_out_benchmark.png", dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path, nargs="?", default=Path(__file__).resolve().parents[1]/"results/transformer")
    plot(p.parse_args().results)
