# Spatial mapping of breast cancer clones and their microenvironments

## Problem statement

Breast tumours contain genetically distinct clones that share tissue with immune and stromal cells. Spatial assays can connect clone identity to nearby cell states and tissue structure. The challenge is to distinguish information carried by biological neighbourhoods from patterns introduced by the size, shape and selection of tissue regions.

This pilot tests whether spatial graph features improve the distinction between invasive disease and ductal carcinoma in situ (DCIS). It also describes how labelled immune-cell composition varies across regions assigned to different clones.

## Research questions

Do spatial neighbourhoods add predictive information about invasive versus in situ breast-cancer histology after accounting for expression, region geometry and sampling? How does the composition of annotated immune cells vary by clone across tissue regions?

The first question benchmarks a transferable histology endpoint. The second describes the clone microenvironment using the authors' genotype-informed assignments. They use separate subsets from the same published study.

## Objectives

1. Join clone assignments, in situ RNA measurements, pathology annotations and region geometry with auditable section and region IDs.
2. Test whether spatial message passing adds value over expression-only, geometry and shuffled-neighbour controls.
3. Compute within-section summaries of annotated immune-cell composition by deposited clone.
4. Establish the inputs and evaluation design for registered whole-slide imagery, single-cell reference mapping and independent clonal reconstruction.

## Expected outcome

The benchmark quantifies how much spatial neighbourhoods add beyond expression and sampling controls. Its outputs include held-out regional scores, clone and pathology maps, and immune-cell summaries by section and clone. A consistent gain over expression-only and shuffled-neighbour models would support testing the graph approach in independent patients.

## Data provenance

Lomakin et al. used whole-genome sequencing and base-specific in situ sequencing (BaSISS) to infer spatial clone maps, alongside targeted RNA in situ sequencing and pathology. This pilot uses small public files from the authors' [Sanger data archive](https://ftp.sanger.ac.uk/pub/cancer/LomakinEtAl_BaSISS/submission/). The preparation script verifies their SHA-256 checksums.

| Subset | Observations and role |
|---|---|
| PD9694a and PD9694c | Two breast tissue sections from one case. The benchmark includes 58 author-selected regions with a pathologist label, clone label, coordinate polygon and expression for 91 targeted genes. |
| PD14780a and PD14780e | Two sections from a different case. The clone microenvironment audit uses 43 author-selected regions with labelled immune-cell counts. |

DCIS means ductal carcinoma in situ. Histopathology labels are supplied by the original study. Clone labels are published assignments. In the 58-region benchmark, the dominant clone differs between sections. The same dominant clone contains both DCIS and invasive regions within each section.

### Primary analysis

The workflow joins each expression row to a pathologist-verified region ID and a polygon from the corresponding expression section. A polygon gives the centroid and relative area. Per-gene features are log1p of RNA signal counts per 100 epithelial nuclei. The target is invasive versus DCIS from the pathology table. Clone IDs annotate the spatial maps and are excluded from model inputs.

Each evaluation direction trains on one entire section and evaluates on the other. Fit standardisation uses the training section only. Spatial models build within-section directed graphs using each region's three nearest neighbours in slide coordinates. The held-out graph uses only coordinates and expression from the held-out section, which assumes that these measurements are available across a whole section at inference.

The graph neural model concatenates each node's expression with the mean expression of its neighbours and uses a learned eight-unit hidden layer. This is one GraphSAGE-style mean-aggregation layer with a logistic output. The non-spatial neural control uses the same architecture and two copies of the node's own expression. The shuffled-graph control gives each node three randomly chosen non-self neighbours. Neural estimates average five fixed seeds. No model used test labels for feature selection or fitting.

The second analysis reports medians of within-region immune fractions per section and published clone. Fractions use the sum of B-cell, T-cell, myeloid and broad immune category counts from the deposit. These summaries do not estimate absolute immune density or causal effects.

## Observed results

![Tissue-region graphs and held-out AUROC by section](results/spatial_graph_benchmark.png)

| Model | Held-out PD9694a AUROC | Held-out PD9694c AUROC |
|---|---:|---:|
| Training prevalence | 0.500 | 0.500 |
| Coordinates only | 0.589 | 0.511 |
| Region area + nuclei count | 1.000 | 0.941 |
| Geometry + nuclei count | 1.000 | 0.916 |
| Expression logistic regression | 0.732 | 0.687 |
| Expression-only neural model | 0.705 | 0.693 |
| Spatial graph neural model | 0.741 | 0.663 |
| Shuffled graph neural model | 0.741 | 0.697 |

The spatial graph showed no consistent gain over expression-only or shuffled-neighbour controls. Region area and nuclei count were far more predictive in the selected regions. Those features may reflect annotation choices, tissue geometry or sampling. They need explicit controls before model performance can support a biological interpretation. The two directional scores use sections from the same patient, with correlated regions. They describe cross-section performance only.

The separate clone audit reports 43 regions across five section-by-clone groups. For example, in PD14780e the median T-cell fraction among labelled immune cells was 12.6% for clone 4 (18 regions) and 9.4% for clone 2 (four regions). The comparison is descriptive and sample sizes are uneven.

## Reproduce

Run these commands from the project directory with Python 3.12.

```bash
python -m pip install -r requirements.txt
python benchmark.py
```

The included regional CSVs are sufficient for the benchmark. To rebuild them from the original eight public files, run the following.

```bash
python prepare.py
python benchmark.py
```

## Repository files

| File | Contents |
|---|---|
| [data/spatial_regions.csv](data/spatial_regions.csv) | One row per section and region. Includes the published clone and pathology labels, polygon centroid, relative area, epithelial nuclei count, and 91 normalised expression features prefixed with `iss_`. |
| [data/clone_immune_regions.csv](data/clone_immune_regions.csv) | Published regional immune-cell counts and calculated fractions by section and clone. |
| [prepare.py](prepare.py) | Downloads and verifies the public source files, joins the metadata, and rebuilds both derived CSVs. |
| [benchmark.py](benchmark.py) | Fits the spatial and non-spatial models, compares the held-out sections, and regenerates the figure and tables. |
| [results](results) | Section metrics, held-out regional scores, region counts by histology and clone, immune-cell summaries, and the benchmark figure. |

The dataset files in this repository are derived tables. The public source files are retrieved separately by the preparation script.

## Multimodal extension

The [integration report](extensions/README.md) covers DAPI registration and benchmarking, spatial transfer from a 26-donor single-cell atlas, and clone reconstruction and microdissection concordance. It includes results and reproduction commands. The [patient-held-out follow-up](transformer/README.md) uses an independent HER2-positive cohort to benchmark a graph transformer and conditional masked-modality reconstruction.

See [Related publications and scope](LITERATURE.md) for published methods and datasets that overlap with this benchmark.

## Command-line audit and browser report

The [spatial pathology audit CLI](spatial_audit/README.md) runs alignment checks, modality and spatial controls, and geometry sensitivity analyses. Each run produces a browser-readable review report and exportable results. The [checked example outputs](examples/spatial_audit) use the public BaSISS and HER2ST cohorts.

## Dental radiograph adaptation

The [DENTEX pilot](dental/README.md) reuses the spatial audit workflow for radiograph-held-out classification and includes a blinded reviewer form and aggregate metrics.

## Research roadmap

| Milestone | Design |
|---|---|
| Image integration | Register raw H&E or DAPI imagery to the spatial region framework. Verify tissue alignment and orientation against reference landmarks. Compare image embeddings with expression, geometry, and joint models. Keep registration and image processing blind to the held-out labels where possible. |
| Single-cell integration | Add the public breast cancer scRNA-seq reference (GSE176078) and map cell states onto spatial profiles. Quantify uncertainty and benchmark the inferred composition against available measured labels. Document the independent reference donors and assay differences. |
| Clonal reconstruction | Reconstruct clone relationships from mutation-level measurements where access and quality allow, map clone proportions, and compare with deposited BaSISS assignments. Use independent genomic or microdissection evidence where available. |
| Graph transformer and generative model | The [HER2 cohort benchmark](transformer/README.md) reports the patient-held-out classifier and separate masked-modality task, including shuffled graphs and modality ablations. A clone-aware multi-patient benchmark remains a follow-up. |
| Clinical and experimental interpretation | Take model errors and spatial overlays to a pathologist and experimental collaborator. Ask whether the maps align with tissue morphology, identify patterns attributable to region selection, and agree on any follow-up assays. |

## Sources

- Lomakin A, Svedlund J, Strell C, et al. [Spatial genomics maps the structure, nature and evolution of cancer clones](https://doi.org/10.1038/s41586-022-05425-2). *Nature*. 2022;611:594–602.
- [Original BaSISS code and data guide](https://github.com/gerstung-lab/BaSISS)
- [GSE176078 breast cancer single-cell reference](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176078) and [S-BIAD537 registered fluorescence image deposit](https://www.ebi.ac.uk/bioimage-archive/galleries/S-BIAD537/)
