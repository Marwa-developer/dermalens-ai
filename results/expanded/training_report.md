# Expanded HAM10000 + BCN20000 model results

This report summarizes held-out, lesion-grouped partitions drawn only from diagnosis-labeled HAM10000 and BCN20000 training records. BCN20000's official challenge test images are not scored because their diagnostic labels are not released.

## Overall held-out results

| Model | Best epoch | Accuracy | Balanced accuracy | Macro-F1 | Weighted-F1 | Validation macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| resnet50_bcn20000 | 8 | 0.7458 | 0.6372 | 0.6218 | 0.7442 | 0.6487 |
| efficientnet_b0_bcn20000 | 8 | 0.7317 | 0.6116 | 0.5906 | 0.7334 | 0.6327 |

## Held-out results by source

Scores are computed separately for each source within the combined lesion-grouped test split. Neither source-specific score is a fully independent external validation because that source also contributes training examples.

| Model | Source | Test images | Accuracy | Balanced accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|
| resnet50_bcn20000 | BCN20000 | 1766 | 0.6648 | 0.5600 | 0.5228 |
| resnet50_bcn20000 | HAM10000 | 1432 | 0.8457 | 0.7693 | 0.7656 |
| efficientnet_b0_bcn20000 | BCN20000 | 1766 | 0.6540 | 0.5698 | 0.5296 |
| efficientnet_b0_bcn20000 | HAM10000 | 1432 | 0.8275 | 0.7025 | 0.6109 |

## Overall per-class test scores

| Model | Code | Category | Precision | Recall | F1 | Support |
|---|---|---|---:|---:|---:|---:|
| resnet50_bcn20000 | AKIEC | Actinic keratosis / intraepithelial carcinoma | 0.4534 | 0.4834 | 0.4679 | 151 |
| resnet50_bcn20000 | BCC | Basal cell carcinoma | 0.7167 | 0.7937 | 0.7532 | 475 |
| resnet50_bcn20000 | BKL | Benign keratosis-like lesion | 0.5303 | 0.5521 | 0.5410 | 317 |
| resnet50_bcn20000 | DF | Dermatofibroma | 0.5172 | 0.4412 | 0.4762 | 34 |
| resnet50_bcn20000 | MEL | Melanoma | 0.6822 | 0.5954 | 0.6358 | 566 |
| resnet50_bcn20000 | NV | Melanocytic nevus | 0.8647 | 0.8659 | 0.8653 | 1558 |
| resnet50_bcn20000 | VASC | Vascular lesion | 0.6481 | 0.9722 | 0.7778 | 36 |
| resnet50_bcn20000 | SCC | Squamous cell carcinoma | 0.5455 | 0.3934 | 0.4571 | 61 |
| efficientnet_b0_bcn20000 | AKIEC | Actinic keratosis / intraepithelial carcinoma | 0.4203 | 0.3841 | 0.4014 | 151 |
| efficientnet_b0_bcn20000 | BCC | Basal cell carcinoma | 0.7168 | 0.7621 | 0.7388 | 475 |
| efficientnet_b0_bcn20000 | BKL | Benign keratosis-like lesion | 0.5518 | 0.5710 | 0.5612 | 317 |
| efficientnet_b0_bcn20000 | DF | Dermatofibroma | 0.3611 | 0.3824 | 0.3714 | 34 |
| efficientnet_b0_bcn20000 | MEL | Melanoma | 0.6090 | 0.6714 | 0.6387 | 566 |
| efficientnet_b0_bcn20000 | NV | Melanocytic nevus | 0.8805 | 0.8280 | 0.8535 | 1558 |
| efficientnet_b0_bcn20000 | VASC | Vascular lesion | 0.6226 | 0.9167 | 0.7416 | 36 |
| efficientnet_b0_bcn20000 | SCC | Squamous cell carcinoma | 0.4694 | 0.3770 | 0.4182 | 61 |

## Protocol and limits

The combined source contains up to 10,015 HAM10000 images and 12,413 BCN20000 training images. BCN20000 `AK` was coarsely mapped into HAM10000's `akiec` label; BCN20000 adds SCC. The official BCN20000 6,533-image test set has no diagnosis labels and is not used for training or scoring.

Exact SHA-256 duplicates are checked across image bytes, and all identical image bytes are reduced to a single row; label-conflicting duplicate records are excluded. This is not a perceptual near-duplicate detector. Lesion IDs are prefixed by source and each lesion group is kept wholly within one split. The test split is held out from training and validation but is not an independent clinical cohort.

These are dermoscopic image classification results for eight represented categories, not a guarantee for arbitrary skin-lesion images, phone photographs, other modalities, or unseen populations. The models are not clinically validated or calibrated, and softmax scores are not medical probabilities. The OOD/unknown class in BCN20000's unreleased-label test data is not covered.

HAM10000 is CC BY-NC 4.0 and BCN20000 is CC BY 4.0. Since the combined data includes HAM10000, retain its non-commercial restriction for the project and derived dataset uses; raw images are excluded from the distributable project archive.

## Sources

- [HAM10000 source and terms](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T).
- [BCN20000 data paper](https://www.nature.com/articles/s41597-024-03387-w).
- [BCN20000 official files and license](https://api.figshare.com/v2/articles/24140028).
- [Dataset-overlap study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7150512/).
