# Checked CLI runs

Download an HTML report from GitHub and open the downloaded file in a browser. The HER2 reports embed source-image crops. The BaSISS report identifies regions by section and coordinates and can be cross-referenced with the [DAPI overlays](../../results/phase2/dapi_registration.jpg).

| Run | Cases | Report | Fold metrics |
|---|---|---|---|
| HER2ST carcinoma versus other tissue | Eight independent patients, 3,157 labelled spots | [HTML](her2-carcinoma/report.html) | [CSV](her2-carcinoma/metrics.csv) |
| HER2ST invasive versus in situ | Three independent patients, 650 labelled spots | [HTML](her2-invasion/report.html) | [CSV](her2-invasion/metrics.csv) |
| BaSISS invasive versus in situ | Two sections from one patient, 58 regions | [HTML](bassis/report.html) | [CSV](bassis/metrics.csv) |

On HER2ST carcinoma versus other tissue, the logistic model with spatially pooled joint features reached mean patient AUROC 0.892. The joint model without neighbours scored 0.847, and the shuffled-neighbour control reached 0.838.

In the BaSISS pilot, the geometry model gave AUROC 1.000 and 0.938 in the two section folds. After overlap weighting on area and nuclei count, the scores were 1.000 and 0.547, with only five and 30 regions receiving nonzero weights. The small common-support sample and single patient limit the interpretation. The sensitivity analysis shows why the report includes retained counts with every adjusted metric.

The checked reports use the [commands and data sources documented here](../../spatial_audit/README.md). GitHub contains sample reports and metrics. A full local run additionally writes all predictions and exact fold settings.
