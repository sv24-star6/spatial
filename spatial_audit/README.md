# Spatial pathology audit

A command-line workflow for comparing image, expression, geometry and spatial models on held-out patients. Each run generates a standalone HTML report for browser-based inspection and research review.

## Run the public examples

Use Python 3.12 from the repository root.

```bash
python -m pip install -r requirements.txt
python -m spatial_audit --bassis --split section --output audit-bassis

git clone https://github.com/almaan/her2st.git her2st
git -C her2st checkout 85df7411b987a7dec3feff9718b869a7a82091ec
python -m spatial_audit --her2 her2st --endpoint carcinoma --output audit-her2
python -m spatial_audit --her2 her2st --endpoint invasion --output audit-invasion
```

Open `report.html` in a browser. In BaSISS and HER2ST invasion runs, label 1 means invasive carcinoma and label 0 means in situ. In the HER2ST carcinoma run, label 1 means carcinoma (invasive or in situ), and label 0 groups the other included tissue labels. BaSISS has one patient and only supports a section-held-out demo. HER2ST uses eight patients for carcinoma versus other tissue, or three for invasive versus in situ. The HER2 adapter uses the published count matrices, original H&E images and spot tables through the repository's existing feature preparation.

The CLI uses regularised logistic regression for all six controls, including spatial models that append a mean of neighbouring features. The separate [graph transformer](../transformer/README.md) uses a different model. Compare their AUROCs as separate experiments.

## Run on your own cohort

```bash
python -m spatial_audit --input spots.csv --images slides.csv --landmarks landmarks.csv \
  --sensitivity geom_area geom_nuclei --output audit-run
```

| File | Required schema |
|---|---|
| `spots.csv` | `patient, section, spot, x, y, label` plus numeric columns beginning with `expr_`, `img_`, and `geom_`. Each prefix needs at least one feature. Labels must be binary 0/1. Coordinate values are native image pixels with origin at the top left. The generic input takes precomputed expression and image features. Supply unique section IDs across patients. |
| `slides.csv` | Optional `section,image` table. Paths are relative to the manifest. The image must be in the same native coordinate frame as the spots. |
| `landmarks.csv` | Optional `patient,section,spot,expected_x,expected_y` table. Use independently checked native image pixel locations. Each section needs at least three non-collinear landmarks to receive a landmark verification result. |

The default split holds out all sections of one patient at a time. Feature ranking, standardisation and model fitting are training-only. Neighbours are drawn within tissue sections. The held-out graph uses test-section coordinates and features. Shuffling permutes graph node identities within the section and preserves node-degree distributions.

An alignment flag stops fitting. The audit checks image bounds when dimensions are available and computes landmark RMSE against the supplied coordinates. Check thresholds in the intended imaging scale. Public demos do not supply independent spot landmarks to this CLI. Their landmark status is reported as unverified. The existing BaSISS registration experiment has its own [landmark and orientation checks](../extensions/README.md#dapi-registration-and-image-benchmark).

The optional sensitivity check uses training-fold medians to define strata for up to three predeclared geometry covariates. It reports weighted metrics in overlapping test strata, balancing both classes within each stratum. A weighted comparison may describe a much smaller subset. Inspect the reported support and interpret the shift as a sensitivity result.

## Outputs

- `alignment.csv` reports bounds, reference landmarks and reasons for flags.
- `metrics.csv`, `summary.csv` and `predictions.csv` give per-fold, macro-average and per-spot results.
- `run.json` records parameters, training groups, feature choices and software versions.
- `report.html` embeds tissue context where images are provided. A reviewer can record an assessment before revealing the published label and spatial model probability, then export the review as CSV.

The report is a research inspection aid. The disagreement set is prioritised by model error and is unsuitable for estimating reviewer accuracy. A review form keeps labels hidden in the interface until reveal, but the standalone file contains the full data. Download records before closing the page.

Use a new or empty output directory for each run. The checked example outputs are in [examples/spatial_audit](../examples/spatial_audit). Run `python -m unittest discover -s tests -v` for the patient split, geometry overlap and alignment perturbation checks.

## Data sources

- [Published BaSISS breast cancer study](https://doi.org/10.1038/s41586-022-05425-2)
- [Published HER2ST breast cancer study](https://doi.org/10.1038/s41467-021-26271-2) and [public study repository](https://github.com/almaan/her2st)
