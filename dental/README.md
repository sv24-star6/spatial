# Dental radiograph audit and blinded review

This pilot adapts the [spatial audit workflow](../spatial_audit/README.md) to dental imaging. It tests whether local image texture, annotated-region geometry or spatial context helps distinguish the published **Caries** and **Deep Caries** labels among premarked teeth on panoramic radiographs. The same graph helper generates true-neighbour and shuffled-neighbour controls.

## Public benchmark

From the public DENTEX validation distribution, 133 annotated candidate regions (101 Caries and 32 Deep Caries) across 44 radiographs were retained for evaluation. All 182 source boxes passed dimension and bounds checks. Five stratified radiograph-grouped folds produced out-of-fold predictions. Exact duplicates, if present, are identified from decoded pixels. Patient identifiers are unavailable in this release, so the split is at radiograph level. Other annotated abnormal teeth can provide neighbouring image texture without providing outcome labels.

| Model | Out-of-fold AUROC | 95% radiograph bootstrap interval |
|---|---:|---:|
| Geometry | 0.551 | 0.414–0.700 |
| Local image texture | 0.630 | 0.472–0.765 |
| Image + geometry | 0.603 | 0.433–0.743 |
| Image + spatial context | 0.563 | 0.432–0.682 |
| Image + shuffled context | 0.535 | 0.391–0.669 |

Local texture provided the highest point estimate, and the intervals are wide. This analysis uses publisher-provided boxes and labels. It does not evaluate tooth or lesion detection from an unmarked radiograph. [Aggregate metrics](results/metrics.csv)

## Reviewer workflow

Download [Dental_Blinded_Review.html](Dental_Blinded_Review.html) and open it in a browser. It includes eight radiographs with cropped and panoramic views, assessment and confidence fields, and a CSV export. Study labels and model outputs are held separately. The checked-in HTML has compressed images for sharing. The source scripts regenerate a larger review copy and a private case key.

For an expert review, share the HTML alone and keep the case key and model outputs separate until the reader returns their assessments. The cases were enriched for model disagreements. Report their review as an error analysis, with independent readers and a representative cohort needed for an accuracy study.

## Reproduce

Install the [repository dependencies](../requirements.txt) and obtain `validation_data.zip` and `validation_triple.json` from the [author distribution](https://huggingface.co/datasets/ibrahimhamamci/DENTEX/tree/main/DENTEX). From the repository root:

```bash
PYTHONPATH=. python dental/benchmark.py /path/to/dentex /path/to/private-results /path/to/review.html
```

The script verifies source checksums and writes fold assignments, metrics, image audit, predictions and the private case key. Keep the generated case key outside the repository while review is underway.

## Dataset credit

DENTEX Challenge, Hamamci et al. (2023), [DOI 10.5281/zenodo.7812323](https://doi.org/10.5281/zenodo.7812323). The files used here come from the authors' [DENTEX distribution](https://huggingface.co/datasets/ibrahimhamamci/DENTEX/tree/main/DENTEX), which lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The embedded image adaptations retain those terms. Images were cropped, outlined, resized and compressed for non-commercial research review.
