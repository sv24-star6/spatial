"""Reconstruct an alteration-set tree and estimate clone fractions from public LCM reads."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import minimize
from sklearn.metrics import adjusted_rand_score

from image_integration import ROOT, PHASE

COLORS = {"grey": "#687480", "green": "#469c65", "purple": "#904fa2", "blue": "#398ccd",
          "red": "#b5484e", "orange": "#e59044", "wt": "#dddede"}


def infer_tree(genotypes, loci):
    mutation_sets = {state: set(np.array(loci)[genotypes.loc[state, [g + "mut" for g in loci]].gt(0)])
                     for state in genotypes.index}
    edges = []
    for child, variants in mutation_sets.items():
        if child == "wt":
            continue
        subset = {state: keys for state, keys in mutation_sets.items() if keys < variants}
        closest = max(map(len, subset.values()))
        parents = sorted(state for state, keys in subset.items() if len(keys) == closest)
        for parent in parents:
            edges.append({"parent_candidate": parent, "child": child,
                          "gained_loci": ",".join(sorted(variants - subset[parent])),
                          "equally_close_parents": len(parents)})
    return pd.DataFrame(edges)


def cluster_audit(cache):
    data = pd.read_csv(cache / "PD9694_genome_data_dec_2020.csv")
    cols = [f"subclonal.fraction.{section}" for section in "acd"]
    known = "discovery.DP.cluster"
    data = data[["ISS_id", *cols, known]].dropna()
    clusters = data[known].nunique()
    inferred = cut_tree(linkage(data[cols].clip(0, 1), method="ward"), n_clusters=clusters).ravel()
    ari = adjusted_rand_score(data[known], inferred)
    return data.assign(reconstructed_cluster=inferred), ari


def fit(mutant, total, alt_reads, depth):
    def objective(p):
        amount = mutant @ p
        size = np.maximum(total @ p, 1e-6)
        true_rate = amount / size
        rate = .002 + .996 * true_rate
        loss = -np.sum(alt_reads * np.log(rate) + (depth-alt_reads) * np.log1p(-rate)) / depth.sum()
        grad_rate = .996 * (mutant - true_rate[:, None] * total) / size[:, None]
        gradient = ((depth * rate - alt_reads) / (rate * (1-rate))) @ grad_rate / depth.sum()
        return loss, gradient
    k = mutant.shape[1]
    result = minimize(objective, np.full(k, 1/k), jac=True, method="SLSQP",
                      bounds=[(0, 1)] * k, constraints=[{"type": "eq", "fun": lambda p: p.sum()-1,
                                                         "jac": lambda p: np.ones(k)}],
                      options={"maxiter": 250, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"Clone mixture fit failed: {result.message}")
    return result.x


def lcm_fractions(cache, genotypes, reads, loci):
    mutant = genotypes[[locus + "mut" for locus in loci]].to_numpy(dtype=float).T
    wild = genotypes[[locus + "wt" for locus in loci]].to_numpy(dtype=float).T
    total = mutant + wild
    reads = reads.set_index("Locus_name", verify_integrity=True).loc[loci]
    positions = pd.read_csv(cache / "PD9694_lcm_positions.csv", dtype={"histo_region": str})
    positions = positions[["WGS_sample", "tissue_id", "histo_region", "spatial_rship"]]
    rng = np.random.default_rng(714)
    values = []
    for sample in positions.WGS_sample:
        if sample + "_Good_depth" not in reads:
            continue
        depth = reads[sample + "_Good_depth"].to_numpy()
        frac = reads[sample + "_MtAllPct"].to_numpy()/100
        good = (depth >= 15) & np.isfinite(frac) & (total.min(axis=1) > 0)
        if good.sum() < 8:
            continue
        M, C, n = mutant[good], total[good], depth[good]
        alt = np.rint(n * frac[good])
        fit_primary = fit(M, C, alt, n)
        if np.linalg.matrix_rank(np.r_[M, C]) < len(genotypes):
            raise ValueError(f"Genotype matrix lacks rank for {sample}.")
        boot = []
        for _ in range(100):
            sampled = rng.integers(len(n), size=len(n))
            boot.append(fit(M[sampled], C[sampled], alt[sampled], n[sampled]))
        bands = np.quantile(boot, [.025, .975], axis=0)
        for i, clone in enumerate(genotypes.index):
            values.append({"WGS_sample": sample, "clone": clone, "loci": good.sum(),
                           "fraction": fit_primary[i], "p025": bands[0, i], "p975": bands[1, i]})
    return pd.DataFrame(values).merge(positions, on="WGS_sample", validate="many_to_one")


def map_comparison(mixes):
    spatial = pd.read_csv(ROOT / "data/spatial_regions.csv", dtype={"region": str})
    anchors = spatial[["section", "region", "x", "y", "clone"]].rename(
        columns={"section": "tissue_id", "region": "histo_region", "clone": "bassis_clone_index"})
    labels = {number: color for number, color in enumerate(c for c in COLORS if c != "wt")}
    cancer = mixes[mixes.clone.ne("wt")]
    best = cancer.loc[cancer.groupby("WGS_sample").fraction.idxmax(),
                      ["WGS_sample", "clone", "fraction", "tissue_id", "histo_region", "spatial_rship"]]
    normal = mixes[mixes.clone.eq("wt")].set_index("WGS_sample").fraction
    best = best.rename(columns={"clone": "top_tumour_clone", "fraction": "top_tumour_fraction"})
    best["total_tumour_fraction"] = 1 - best["WGS_sample"].map(normal)
    best = best.merge(anchors, on=["tissue_id", "histo_region"], validate="many_to_one")
    best["bassis_clone"] = best.bassis_clone_index.map(labels)
    best["confidence_subset"] = best.spatial_rship.isin(["high", "medium"]) & (best.total_tumour_fraction >= .1)
    best["dominant_clone_match"] = best.top_tumour_clone.eq(best.bassis_clone)
    return best


def plot_mixes(mixes, anchors, output):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained",
                               gridspec_kw={"width_ratios": [1.5, 1]})
    pivot = mixes.pivot(index="WGS_sample", columns="clone", values="fraction")
    bottom = np.zeros(len(pivot))
    for clone, color in COLORS.items():
        a.barh(pivot.index, pivot[clone], left=bottom, label=clone, color=color)
        bottom += pivot[clone]
    a.invert_yaxis()
    a.set(xlabel="LCM clone fraction estimate", title="Mutation read mixtures")
    a.legend(ncol=4, fontsize=7, frameon=False)
    for panel, (section, frame) in enumerate(anchors.groupby("tissue_id")):
        offset = panel * 40
        b.scatter(frame.x/1000 + offset, frame.y/1000, s=64, c=frame.top_tumour_clone.map(COLORS),
                  edgecolors=np.where(frame.dominant_clone_match, "black", "#d35f36"), linewidths=1.8)
        for row in frame.itertuples():
            b.annotate(row.histo_region, (row.x/1000 + offset, row.y/1000), xytext=(3, 3),
                       textcoords="offset points", fontsize=7)
        b.text(offset + 15, 0, section, ha="center")
    b.invert_yaxis()
    b.set_title("Matched spatial regions")
    b.set(xlabel="Within-section X with panel offset (thousand px)", ylabel="Y (thousand px)")
    fig.suptitle("Independent microdissection reads and published BaSISS clone calls")
    fig.savefig(output / "lcm_spatial_clones.png", dpi=160)
    plt.close(fig)


def run(cache, output):
    output.mkdir(parents=True, exist_ok=True)
    genotypes = pd.read_csv(cache / "PD9694_tree.csv", index_col=0)
    reads = pd.read_csv(cache / "PD9694_lcm_reads.csv")
    loci = [g for g in reads.Locus_name if g + "mut" in genotypes and g + "wt" in genotypes]
    lineage = infer_tree(genotypes, loci)
    cluster, ari = cluster_audit(cache)
    mixes = lcm_fractions(cache, genotypes, reads, loci)
    anchors = map_comparison(mixes)
    lineage.to_csv(output / "clonal_tree_edges.csv", index=False)
    cluster.to_csv(output / "wgs_mutation_clusters.csv", index=False, float_format="%.7g")
    mixes.to_csv(output / "lcm_clone_fractions.csv", index=False, float_format="%.7g")
    anchors.to_csv(output / "lcm_bassis_comparison.csv", index=False, float_format="%.7g")
    sample = anchors[anchors.confidence_subset]
    pd.DataFrame([{"wgs_cluster_comparison_variants": len(cluster), "wgs_cluster_adjusted_rand": ari,
                   "eligible_lcm_samples": mixes.WGS_sample.nunique(), "mapped_lcm_samples": len(anchors),
                   "primary_comparison_samples": len(sample),
                   "primary_dominant_clone_matches": int(sample.dominant_clone_match.sum())}]).to_csv(
        output / "clonal_reconstruction_metrics.csv", index=False, float_format="%.7g")
    plot_mixes(mixes, anchors, output)
    print(lineage.to_string(index=False))
    print(f"Discovery WGS clustering ARI: {ari:.3f} ({len(cluster)} variants)")
    print(f"LCM samples: {mixes.WGS_sample.nunique()}; matching regions {len(anchors)}; "
          f"primary dominant-clone matches {sample.dominant_clone_match.sum()}/{len(sample)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--output", type=Path, default=PHASE)
    args = cli.parse_args()
    run(args.cache, args.output)
