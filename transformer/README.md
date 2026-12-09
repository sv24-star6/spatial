# Patient-held-out graph transformer and masked-modality reconstruction

## Questions

Can local spatial attention improve the classification of pathology-annotated breast tissue across patients? Can H&E texture predict masked expression features, and can expression predict masked H&E features in an unseen patient?

The original BaSISS pilot has one case with paired expression, DAPI and the invasion endpoint. This follow-up uses an independent public HER2-positive cohort from [Andersson et al.](https://doi.org/10.1038/s41467-021-26271-2) for patient-held-out benchmarking. The analysis uses the [authors' public data repository](https://github.com/almaan/her2st/tree/85df7411b987a7dec3feff9718b869a7a82091ec) and data described in [Zenodo 4751624](https://zenodo.org/records/4751624).

## Endpoints and cohort

| Benchmark | Outcome | Patients | Spots |
|---|---|---:|---:|
| Carcinoma classification | Invasive or in situ carcinoma vs connective, immune, glandular or adipose tissue | 8 | 3,157 |
| Invasion classification | Invasive carcinoma vs cancer in situ, restricted to spots with either label | 3 | 650 |
| Masked reconstruction | Predict expression from image texture or image texture from expression | 8 | 3,157 |

Preparation retained one section with matched measurements per patient and excluded undetermined pathology labels. A J1 label table lacked matching image and expression files in the pinned repository. Invasion evaluation used A, G and H, the three matched patients with both labels. Each invasion fold trained on two patients.

## Registration and features

Expression identifiers and pathology annotations were joined to the authors' array-to-image spot-selection table on integer spot coordinates. H&E patches came from the unannotated original images. The registration overlays check alignment against tissue boundaries. The patch half-width was one third of the median native-pixel interspot distance in each section. Each patch was resized to 32 × 32 pixels and represented by 32 colour and gradient features.

![H&E and aligned spot centres](../results/transformer/registered_her2_images.jpg)

Expression was library-size normalised and log-transformed. Sixty-four genes were selected by variance within the training patients in each fold from the 12,689 genes present in all matrices. Feature standardisation was fit within each training fold. Tissue geometry used normalised image coordinates as a separate baseline. Whole test sections contributed unlabelled feature and coordinate information to their graphs. The labelled spot inclusion criteria define the evaluated population, especially for invasion prediction within known carcinoma.

## Models and controls

The graph model uses two local multihead attention blocks over each spot and its six nearest neighbours within a section, with width 32. No edges connect patients. The pointwise control uses the same parameterised blocks with self-only attention. The shuffled control permutes the node identities of each graph, preserving its degree distribution while disrupting actual tissue neighbourhoods. Logistic regression provides geometry-only, expression-only, image-only and joint baselines. All neural runs used 40 epochs and a fixed optimiser and seed schedule. No test patient was used for tuning.

The masked task removes one complete modality from every spot in the held-out section. The conditional Gaussian decoder predicts a mean and a diagonal standard deviation for the missing features. It is trained on paired observations from the other seven patients using Gaussian negative log-likelihood. Training-mean and ridge controls use the same fold-specific target transformation. Evaluation reports patient-level RMSE, mean Pearson correlation over nonconstant features, Gaussian negative log-likelihood and empirical 90% interval coverage. Outputs reconstruct feature vectors, so evaluation does not measure raw pixel or whole-transcriptome recovery.

## Results

![Patient AUROCs and masked-modality reconstruction errors](../results/transformer/patient_held_out_benchmark.png)

Metrics below are unweighted means across held-out patients.

| Model | Carcinoma AUROC (8 patients) | Invasion AUROC (3 patients) |
|---|---:|---:|
| Expression logistic | 0.791 | 0.660 |
| Image logistic | 0.805 | 0.812 |
| Geometry logistic | 0.564 | 0.733 |
| Joint logistic | 0.847 | 0.785 |
| Joint pointwise attention | 0.805 | 0.793 |
| Joint shuffled graph | 0.817 | 0.836 |
| Expression spatial graph | 0.791 | 0.757 |
| Image spatial graph | 0.827 | **0.899** |
| Joint spatial graph | **0.891** | 0.894 |

For the eight-patient endpoint, the joint spatial graph outperformed joint logistic regression in six of eight folds and the joint shuffled graph in all eight folds. Its patient AUROCs ranged from 0.792 to 0.973. For the three-patient invasion endpoint, the image-only and joint graph means were close. The joint model had patient AUROCs of 0.943, 0.979 and 0.759.

| Reconstruction model | Masked expression RMSE | Masked image RMSE |
|---|---:|---:|
| Training mean | **1.010** | **1.036** |
| Ridge | 1.030 | 1.105 |
| Pointwise Gaussian | 1.022 | 1.058 |
| Shuffled-graph Gaussian | 1.058 | 1.068 |
| Spatial-graph Gaussian | 1.030 | 1.086 |

The spatial Gaussian decoder did not improve RMSE over the training mean in either direction. Its nominal 90% intervals covered 81.0% of masked expression values and 77.8% of masked image features, on average across patients. The spatial model had the largest mean feature correlation for masked image texture (0.271), indicating some within-patient pattern recovery despite worse absolute error and interval coverage.

For comparisons with published HER2ST, graph and masked-reconstruction work, see [Related publications and scope](../LITERATURE.md).

## Interpretation

This is a retrospective benchmark on an independent cohort with different assays from BaSISS. The eight-patient task tests carcinoma against other annotated tissue. The closer invasive versus in situ endpoint has only three patients, and its folds are sensitive to between-patient and staining differences. Evaluation uses author annotations rather than independent clinical outcomes. Image patch descriptors provide a compact baseline for this study and do not test a pretrained pathology foundation model. The current data do not provide matched genomic clone labels for evaluating patient-held-out clone reconstruction.

## Reproduce

Run from the repository root. The author repository includes the public inputs. The local feature cache is generated by the preparation script and does not need to be committed.

```bash
python -m pip install -r requirements.txt
python -m pip install -r transformer/requirements.txt --index-url https://download.pytorch.org/whl/cpu
git clone https://github.com/almaan/her2st.git /path/to/her2st
git -C /path/to/her2st checkout 85df7411b987a7dec3feff9718b869a7a82091ec
python transformer/prepare.py /path/to/her2st /path/to/features.npz
python transformer/benchmark.py /path/to/features.npz --endpoint carcinoma
python transformer/benchmark.py /path/to/features.npz --endpoint invasion
python transformer/plot.py
```

The [results directory](../results/transformer) includes the image alignment audit, patient-specific classification and reconstruction metrics, and held-out joint-model scores.
