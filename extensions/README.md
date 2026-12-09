# Spatial integration and genomic cross-checks

Three analyses extend the original benchmark on public breast-cancer data. The DAPI and atlas integrations use the two PD9694 sections from one patient.

## DAPI registration and image benchmark

The published expression-panel DAPI TIFFs and ROI polygons share the same native pixel frame. The published segmented nuclear coordinates are in micrometres. The [upstream BaSISS code](https://github.com/gerstung-lab/BaSISS/blob/6ec6725ef1c875f45c2c83be7348e14f73d087cc/basiss/sc_annot/_direct_typing.py#L55) specifies 0.325 µm per pixel, so the analysis divided the nuclear coordinates by 0.325 before overlaying them. No fitted rotation or warp was needed.

The orientation audit sampled 5,000 segmented nuclear centres per section. Native orientation produced mean core-minus-ring intensities of 9.60 and 19.42 on the 8-bit scale. The best mirrored or swapped alternatives produced 0.08 and 0.09. Visual overlays check ROI boundaries and representative nuclear landmarks. These landmarks come from the deposited segmentation of the same DAPI images. The audit checks coordinate alignment and orientation.

![DAPI regions and landmarks](../results/phase2/dapi_registration.jpg)

Each ROI embedding uses up to 48 sampled, fixed 32 × 32 pixel nuclear-centred image patches. Intensity quantiles, gradient statistics and orientation histograms describe each patch. Medians and interquartile ranges form the 36-dimensional regional vector. Feature extraction did not use pathology labels. Logistic regression and standardisation were fit on one entire section and tested on the other.

| Inputs | PD9694a AUROC | PD9694c AUROC |
|---|---:|---:|
| Expression | 0.732 | 0.687 |
| Geometry and nuclei count | 1.000 | 0.916 |
| DAPI texture | 0.902 | 0.820 |
| DAPI and expression | 0.821 | 0.783 |
| Expression and geometry | 0.857 | 0.777 |
| DAPI, expression and geometry | 0.955 | 0.836 |

DAPI texture separated histology better than expression alone in both directions. Geometry alone gave the best scores in this selected-region sample. This result is compatible with selection by region size or nuclei count. It does not establish predictive performance in a new patient.

## Single-cell reference transfer

[GSE176078](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078) supplied 100,064 droplet scRNA-seq profiles from 26 reference donors. The study identifier is `orig.ident`. The spatial target is a separate BaSISS case. The atlas uses UMI counts across the transcriptome. The target assay measures a preselected RNA in situ sequencing panel in tissue. The analysis matched 85 probes to atlas genes using the deposit's gene-name map and required at least three matched counts per cell or nucleus. After this threshold, 99,396 atlas cells were eligible.

The model grouped independent atlas labels into epithelial, stromal, endothelial and immune states, built a profile per donor and state, and used donor-balanced templates to score each spatial nucleus. The figure shows mean weights of mapped nuclei per ROI. These relative weights describe reference similarity within the covered nuclei. The 2.5th and 97.5th percentiles across 100 donor bootstrap draws quantify sensitivity to reference donor composition. They do not cover assay bias or uncertainty from nuclei excluded by the coverage threshold.

![Spatial reference state projections](../results/phase2/atlas_spatial_maps.png)

| Check | PD9694a | PD9694c |
|---|---:|---:|
| Mapped nuclei / joined nuclei | 9,741 / 119,136 | 2,975 / 86,853 |
| Nuclei with an epithelial or fibroblast/PVL label and a prediction | 5,954 | 1,272 |
| Epithelial vs stromal nucleus-level AUROC | 0.99996 | 0.99986 |
| Regions with at least 10 eligible labelled nuclei | 17 | 24 |
| Mean absolute error in conditional regional epithelial fraction | 0.006 | 0.015 |

Median leave-one-reference-donor-out balanced accuracy was 0.883. The target-label comparison uses the deposit's epithelial and fibroblast/PVL assignments, which derive from marker information in the same targeted ISS assay. The high agreement is an assay-concordance check with partly shared marker information. Immune and endothelial maps and overall population fractions lack an equivalent independent ground truth. Region-level benchmarks are conditional on nuclei with one of the two eligible labels.

## Clonal reconstruction and microdissection

The public WGS mutation table supplied three-section cancer-cell fraction profiles. Ward clustering of 22 variants with complete fractions and reported cluster membership gave an adjusted Rand index of 0.763 against the study's discovery clusters, using the same number of clusters. Separately, mutation-set containment on the published copy-number-aware genotype panel recovered six ancestral relationships. That step reconstructs the relationships implied by the published genotypes.

The analysis fitted normal and clone mixture weights to independently measured laser-capture microdissection (LCM) alternate read fractions, conditional on the published mutant and wild-type copy counts. The model weighted by read depth. It required at least eight loci with depth ≥15 and calculated 100 locus-bootstrap intervals. It fitted 19 of the 20 LCM samples with deposited read counts. Nine matched evaluated image regions through the deposited mapping, and seven met the prespecified high/medium spatial match and estimated tumour fraction ≥0.1 checks. The dominant LCM and deposited BaSISS tumour-clone labels agreed in those seven regions.

![LCM clone fraction estimates and matched regions](../results/phase2/lcm_spatial_clones.png)

The LCM comparison uses a separate DNA measurement from the same patient and shared published genotype anchors. The original study also used these LCM data for validation. The bootstrap intervals reflect locus sensitivity under the fitted mixture model. They do not account for spatial mismatch, anchor uncertainty, or independent-patient variability.

## Patient-held-out follow-up

The [independent HER2 cohort benchmark](../transformer/README.md) now reports graph-transformer and masked-modality results. The design notes below explain the limitations of using the original BaSISS cases for these tests.

### Design for the BaSISS analyses

The current analysis has one patient with matched DAPI, expression and a common DCIS/invasive ROI endpoint. The other BaSISS case contributes tissue-region immune counts with different histology categories. Atlas reference donors have no paired images for this endpoint. This setup cannot support a patient-held-out transformer comparison or a patient-held-out masked-modality test. A published [nine-patient breast Visium study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11655296/) provides a candidate for additional benchmarking, with tumour vs microenvironment spot annotations that would need endpoint harmonisation.

For the supervised benchmark, use patient-grouped training, tuning and test partitions with multiple labelled cases. Compare image-only, expression-only and combined models against a parameter-matched non-graph network, the existing message-passing model, and degree-matched shuffled graphs. Report held-out patient AUROC, average precision, and patient-level uncertainty.

For the separate masked-modality task, mask image or expression embeddings in held-out tissue from a held-out patient. Train on development patients, predict the masked features, and compare against training means, ridge regression and matched small decoders. Report per-patient reconstruction error and correlation separately for each modality.

## Reproduce

Run from the repository root with Python 3.12. Source files total about 2.1 GB compressed or on disk before the atlas extraction. Allow at least 5 GB working disk for the inputs and extraction. The manifest records source URLs and checksums.

```bash
python -m pip install -r requirements.txt
python extensions/fetch_inputs.py --cache /path/to/spatial_source
python extensions/image_integration.py --cache /path/to/spatial_source
python extensions/single_cell_integration.py --cache /path/to/spatial_source
python extensions/clonal_reconstruction.py --cache /path/to/spatial_source
```

The input downloader also supports `--group image`, `--group atlas`, and `--group clones`. The [results directory](../results/phase2) contains compact derived tables and figures.

## Sources

- [Lomakin et al., Nature, 2022](https://doi.org/10.1038/s41586-022-05425-2) and the [BaSISS public data deposit](https://ftp.sanger.ac.uk/pub/cancer/LomakinEtAl_BaSISS/submission/)
- [Wu et al., Nature Genetics, 2021](https://doi.org/10.1038/s41588-021-00911-1) and [GSE176078](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078)
