# Related publications and scope of the results

This focused literature check covers the source studies and closely related methods for spatial breast cancer analysis, tissue classification and masked reconstruction. The comparisons describe the tasks and evaluation designs in the papers reviewed. They do not establish priority across the full literature.

| Publication | What was already published | How this repository uses or extends that work |
|---|---|---|
| Andersson et al., 2021, [Nature Communications](https://doi.org/10.1038/s41467-021-26271-2) and the [HER2ST deposit](https://doi.org/10.5281/zenodo.4751624) | HER2-positive spatial transcriptomics, H&E imagery and pathologist annotations, with expression-based tumour annotation and analysis of tumour-associated cells. | The `transformer/` benchmark reuses the cohort and labels. It evaluates supervised carcinoma-versus-other-tissue classification in eight held-out patients and invasive-versus-in-situ classification in the three eligible patients. Its reported AUROCs are specific to these splits, features and controls. |
| Zeng et al., 2022, [Hist2ST, Briefings in Bioinformatics](https://doi.org/10.1093/bib/bbac297) | Combined histology patches, a transformer and a graph module to predict spatial gene expression, including on HER2-positive breast cancer data. | The use of transformers and graphs on this cohort has precedent. The primary endpoint here is pathology-label classification from measured expression and simple H&E features. The reconstruction experiment separately masks an entire modality at test time and evaluates both prediction directions against a training mean and ridge regression. |
| Liu et al., 2026, [Medical Image Analysis](https://doi.org/10.1016/j.media.2025.103889) | Used cross-modal mask reconstruction and contrastive learning for H&E-to-spatial-expression prediction. | Masking across histology and expression is an established strategy. This repository reports a small conditional Gaussian benchmark on held-out patients. It reports reconstruction error and interval coverage in addition to correlations. |
| Lomakin et al., 2022, [Nature](https://doi.org/10.1038/s41586-022-05425-2) | Published BaSISS clone maps and evaluated them against laser-capture microdissection sequencing. | The BaSISS analysis reuses the published case, genotypes and microdissection measurements. The seven matched dominant-clone calls are a concordance result from this reanalysis of the original validation material. |

## Interpretation of the repository results

The eight-patient joint graph achieved mean AUROC **0.891**, compared with **0.847** for joint logistic regression and **0.817** for the shuffled graph. For the narrower invasion endpoint, mean AUROC was **0.899** for the image-only graph and **0.894** for the joint graph across three patients. The spatial decoder had higher reconstruction RMSE than the training mean in both directions.

The papers reviewed cover several of the same components and datasets. The focused search did not identify a report with the same combination of pathology endpoints, patient splits, shuffled-graph controls and bidirectional masked reconstruction metrics. That finding supports describing the repository as a reproducible secondary-data benchmark while leaving broader novelty claims open.

[Transformer methods and results](transformer/README.md) · [BaSISS integration report](extensions/README.md)
