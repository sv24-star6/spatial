"""Transfer broad cell-state signatures from the Wu atlas to targeted ISS nuclei."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from image_integration import ROOT, PHASE, MICRONS_PER_PIXEL, nuclei_for_polygon, polygons

ATLAS = "Wu_etal_2021_BRCA_scRNASeq"
STATES = ("epithelial", "stromal", "endothelial", "immune")
MAJOR = {"Cancer Epithelial": "epithelial", "Normal Epithelial": "epithelial",
         "CAFs": "stromal", "PVL": "stromal", "Endothelial": "endothelial",
         "T-cells": "immune", "Myeloid": "immune", "Plasmablasts": "immune", "B-cells": "immune"}
ISS_LABEL = {"Epithelial broad": "epithelial", "Fibroblasts + PVL": "stromal"}
SHAPES = {"PD9694a": (34269, 27705), "PD9694c": (21721, 31253)}


def match_panel(cache, atlas_genes):
    available = pd.read_csv(cache / "PD9694a_expression_expression_per_nucleus.csv", nrows=0)
    rename = pd.read_csv(cache / "gene_rename_table_temp_annot.csv")
    matched = (rename[rename.expression_panel][["old", "new"]].drop_duplicates()
               .rename(columns={"old": "iss_gene", "new": "atlas_gene"}))
    return matched[matched.iss_gene.isin(available) & matched.atlas_gene.isin(atlas_genes)].sort_values("iss_gene")


def atlas_counts(cache, genes, barcodes, panel):
    index = pd.Index(genes)
    selected = index.get_indexer(panel.atlas_gene)
    key = np.full(len(genes), -1, dtype=np.int16)
    if len(set(selected)) != len(selected) or (selected < 0).any():
        raise ValueError("Panel contains duplicated or absent atlas features.")
    key[selected] = np.arange(len(selected))
    target = cache / "wu_matched_panel.npz"
    source = cache / ATLAS / "count_matrix_sparse.mtx"
    with source.open() as handle:
        line = next(handle)
        while line.startswith("%"):
            line = next(handle)
        dimensions = list(map(int, line.split()))
    if dimensions[:2] != [len(genes), len(barcodes)]:
        raise ValueError("Atlas matrix and annotation dimensions disagree.")
    if target.exists():
        with np.load(target) as saved:
            if (np.array_equal(saved["genes"], panel.atlas_gene.astype(str).to_numpy(dtype=str))
                    and saved["counts"].shape == (len(barcodes), len(selected))):
                return saved["counts"]
    counts = np.zeros((len(barcodes), len(selected)), dtype=np.int32)
    total = 0
    for block in pd.read_csv(source, sep=r"\s+", skiprows=2,
                             names=["gene", "cell", "count"], dtype=np.int32, chunksize=1_000_000):
        total += len(block)
        mapped = key[block.gene.to_numpy() - 1]
        kept = mapped >= 0
        np.add.at(counts, (block.cell.to_numpy()[kept] - 1, mapped[kept]), block["count"].to_numpy()[kept])
    if total != dimensions[2]:
        raise ValueError("Atlas matrix has an unexpected number of entries.")
    np.savez_compressed(target, counts=counts, genes=panel.atlas_gene.to_numpy(dtype=str))
    return counts


def reference(cache):
    folder = cache / ATLAS
    genes = pd.read_csv(folder / "count_matrix_genes.tsv", header=None)[0]
    barcodes = pd.read_csv(folder / "count_matrix_barcodes.tsv", header=None)[0]
    meta = pd.read_csv(folder / "metadata.csv", index_col=0).reindex(barcodes)
    if meta["celltype_major"].isna().any():
        raise ValueError("Atlas barcodes and metadata failed to join.")
    panel = match_panel(cache, genes)
    counts = atlas_counts(cache, genes, barcodes, panel)
    sizes = counts.sum(axis=1)
    donor = meta["orig.ident"].to_numpy()
    state = meta["celltype_major"].map(MAJOR).to_numpy()
    return panel, counts[sizes >= 3], donor[sizes >= 3], state[sizes >= 3]


def donor_profiles(counts, donors, states):
    unique = np.unique(donors)
    profile = np.full((len(unique), len(STATES), counts.shape[1]), np.nan)
    for i, donor in enumerate(unique):
        for j, state in enumerate(STATES):
            selected = counts[(donors == donor) & (states == state)]
            if len(selected) >= 10:
                profile[i, j] = (selected / selected.sum(axis=1, keepdims=True)).mean(axis=0)
    return unique, profile


def template(profile):
    centroid = np.nanmean(profile, axis=0) + 1e-4
    return centroid / centroid.sum(axis=1, keepdims=True)


def weights(counts, signatures):
    scale = np.minimum(1, 10 / np.maximum(counts.sum(axis=1), 1))
    return softmax((counts @ np.log(signatures).T) * scale[:, None], axis=1)


def reference_audit(counts, donors, states, names, profiles):
    result = []
    for i, donor in enumerate(names):
        here = donors == donor
        pred = np.array(STATES)[weights(counts[here], template(np.delete(profiles, i, axis=0))).argmax(axis=1)]
        actual = states[here]
        observed = np.unique(actual)
        recalls = [np.mean(pred[actual == label] == label) for label in observed]
        result.append({"donor": donor, "cells_with_3_panel_counts": here.sum(),
                       "observed_classes": len(observed), "balanced_accuracy": np.mean(recalls)})
    return pd.DataFrame(result)


def plot_map(summary, regions, output):
    points = summary.merge(regions[["section", "region", "x", "y"]],
                           on=["section", "region"], validate="one_to_one")
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.7), layout="constrained")
    for (section, group), row in zip(points.groupby("section"), axes):
        for state, ax in zip(STATES, row):
            pts = ax.scatter(group.x/1000, group.y/1000, c=group[f"{state}_weight"],
                             cmap="viridis", vmin=0, vmax=1, s=32, edgecolor="white", linewidth=.3)
            ax.invert_yaxis()
            ax.set_aspect("equal")
            ax.set_title(f"{section} · {state}", fontsize=10)
            ax.set(xlabel="X (kpx)", ylabel="Y (kpx)")
    fig.colorbar(pts, ax=axes, label="Mean atlas-derived state weight", shrink=.85)
    fig.suptitle("Single-cell reference projection onto breast tissue regions")
    fig.savefig(output / "atlas_spatial_maps.png", dpi=140)
    plt.close(fig)


def run(cache, output):
    output.mkdir(parents=True, exist_ok=True)
    panel, counts, donors, states = reference(cache)
    names, profiles = donor_profiles(counts, donors, states)
    primary = template(profiles)
    rng = np.random.default_rng(214)
    signatures = [template(profiles[rng.integers(len(names), size=len(names))]) for _ in range(100)]
    regions = pd.read_csv(ROOT / "data/spatial_regions.csv", dtype={"region": str})
    audit, summaries = [], []
    for section, local in regions.groupby("section"):
        annotations = pd.read_csv(cache / f"{section}_expression_nuclei_annot.csv",
                                  usecols=["nucl_id", "assignment", "x", "y"],
                                  dtype={"assignment": "string"}).set_index("nucl_id",
                                                                                       verify_integrity=True)
        expr = pd.read_csv(cache / f"{section}_expression_expression_per_nucleus.csv",
                           usecols=["assigned_nucl", *panel.iss_gene]).set_index("assigned_nucl",
                                                                                verify_integrity=True)
        matching = annotations.join(expr[panel.iss_gene], how="inner", validate="one_to_one")
        values = matching[panel.iss_gene].to_numpy()
        accepted = values.sum(axis=1) >= 3
        declared = matching.assignment.map(ISS_LABEL).fillna("").to_numpy()
        evaluable = accepted & np.isin(declared, ("epithelial", "stromal"))
        xy = matching[["x", "y"]].to_numpy() / MICRONS_PER_PIXEL
        shapes = polygons(cache / f"Exp_{section}_path.svg", SHAPES[section])
        probabilities = weights(values, primary)
        epi_score = probabilities[:, 0] / np.maximum(probabilities[:, :2].sum(axis=1), 1e-20)
        truth = declared[evaluable] == "epithelial"
        audit.append({"section": section, "joined_nuclei": len(matching),
                      "mapped_nuclei": accepted.sum(),
                      "labelled_binary_nuclei": evaluable.sum(),
                      "epithelial_vs_stromal_auroc": roc_auc_score(truth, epi_score[evaluable]),
                      "balanced_accuracy_at_half": balanced_accuracy_score(truth, epi_score[evaluable] >= .5)})
        for region in local.region:
            indices = nuclei_for_polygon(xy, shapes[region])
            passed = indices[accepted[indices]]
            measured = indices[evaluable[indices]]
            row = {"section": section, "region": region, "total_nuclei": len(indices),
                   "mapped_nuclei": len(passed), "matched_labelled_nuclei": len(measured)}
            if len(passed):
                boot = np.array([weights(values[passed], t).mean(axis=0) for t in signatures])
                intervals = np.quantile(boot, [.025, .975], axis=0)
                for j, state in enumerate(STATES):
                    row.update({f"{state}_weight": probabilities[passed, j].mean(),
                                f"{state}_p025": intervals[0, j], f"{state}_p975": intervals[1, j]})
            if len(measured):
                row["observed_epithelial_fraction_binary"] = np.mean(declared[measured] == "epithelial")
                row["estimated_epithelial_fraction_binary"] = epi_score[measured].mean()
            summaries.append(row)
    panel.to_csv(output / "atlas_shared_gene_panel.csv", index=False)
    ref = reference_audit(counts, donors, states, names, profiles)
    ref.to_csv(output / "atlas_donor_holdout.csv", index=False, float_format="%.7g")
    summary = pd.DataFrame(summaries)
    plot_map(summary, regions, output)
    summary.to_csv(output / "atlas_spatial_state_weights.csv", index=False, float_format="%.7g")
    audit = pd.DataFrame(audit)
    for section, group in summary.groupby("section"):
        expected = group["observed_epithelial_fraction_binary"]
        estimated = group["estimated_epithelial_fraction_binary"]
        good = group["matched_labelled_nuclei"] >= 10
        target = audit.section.eq(section)
        audit.loc[target, "regions_with_10_labelled_nuclei"] = good.sum()
        audit.loc[target, "region_epithelial_fraction_mae"] = abs(expected[good] - estimated[good]).mean()
        audit.loc[target, "region_epithelial_fraction_spearman"] = spearmanr(expected[good], estimated[good]).statistic
    audit.to_csv(output / "atlas_iss_concordance.csv", index=False, float_format="%.7g")
    print(f"Atlas: {len(panel)} shared probes, {len(names)} donors, {len(counts)} panel-covered cells")
    print(f"Median donor-held-out balanced accuracy: {ref.balanced_accuracy.median():.3f}")
    print(audit.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=PHASE)
    args = parser.parse_args()
    run(args.cache, args.output)
