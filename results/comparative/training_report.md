# Comparative model training results

All metrics below are from held-out lesion-grouped HAM10000 test data. Checkpoints were selected by validation macro-F1; the test set was evaluated after selection.

| Model | Best epoch | Test accuracy | Balanced accuracy | Macro-F1 | Weighted-F1 | Best validation macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| resnet50 | 7 | 0.8253 | 0.6661 | 0.6611 | 0.8186 | 0.7493 |
| efficientnet_b0 | 8 | 0.8260 | 0.6800 | 0.6726 | 0.8224 | 0.7427 |

## Per-class test scores

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---:|---:|---:|---:|
| resnet50 | akiec | 0.4394 | 0.6304 | 0.5179 | 46 |
| resnet50 | bcc | 0.7375 | 0.7973 | 0.7662 | 74 |
| resnet50 | bkl | 0.7266 | 0.5924 | 0.6526 | 157 |
| resnet50 | df | 0.5000 | 0.4118 | 0.4516 | 17 |
| resnet50 | mel | 0.6106 | 0.4340 | 0.5074 | 159 |
| resnet50 | nv | 0.8998 | 0.9468 | 0.9227 | 958 |
| resnet50 | vasc | 0.7727 | 0.8500 | 0.8095 | 20 |
| efficientnet_b0 | akiec | 0.4286 | 0.5870 | 0.4954 | 46 |
| efficientnet_b0 | bcc | 0.6630 | 0.8243 | 0.7349 | 74 |
| efficientnet_b0 | bkl | 0.6748 | 0.5287 | 0.5929 | 157 |
| efficientnet_b0 | df | 0.6364 | 0.4118 | 0.5000 | 17 |
| efficientnet_b0 | mel | 0.5857 | 0.5157 | 0.5485 | 159 |
| efficientnet_b0 | nv | 0.9214 | 0.9426 | 0.9319 | 958 |
| efficientnet_b0 | vasc | 0.8636 | 0.9500 | 0.9048 | 20 |

## Protocol and limits

The source set contains 10,015 dermatoscopic images with the original seven HAM10000 labels. Splits were grouped by `lesion_id` (7,152 train, 1,432 validation, 1,431 test); no lesion groups cross partitions. Training used ImageNet-pretrained weights, 224 × 224 RGB inputs, ImageNet normalization, training-only augmentation, class-weighted cross-entropy, and validation-macro-F1 early stopping. See `split_report.json` for class supports and leakage checks.

HAM10000 is a non-commercial research dataset. This seven-class taxonomy does not cover all skin lesions, and the models are not clinically validated. Scores do not establish diagnosis, rule out disease, or guarantee performance on other cameras, populations, or settings. Rare-class estimates have limited test support.

## Sources

- [HAM10000 at Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T), CC BY-NC 4.0.
- [HAM10000 dataset paper](https://www.nature.com/articles/sdata2018161).
- [ISIC Archive](https://www.isic-archive.com/).
