# DermaLens AI verification report

## Current expanded models

Both eight-class models were trained on the combined labeled HAM10000 and BCN20000 training records. The 22,428 source rows were processed with exact SHA-256 byte checks; 49 duplicate rows were removed, including four rows involved in duplicate-label conflicts. The final lesion-grouped split contains 15,983 train, 3,198 validation, and 3,198 test records, with zero lesion-group overlap between partitions. BCN20000's official 6,533-image test partition has no released diagnostic labels and was not used for scoring.

| Model | Best epoch | Held-out accuracy | Balanced accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|
| ResNet50, HAM10000 + BCN20000 | 8 | 0.7458 | 0.6372 | 0.6218 | 0.7442 |
| EfficientNet-B0, HAM10000 + BCN20000 | 8 | 0.7317 | 0.6116 | 0.5906 | 0.7334 |

Neither model reached the requested 90% accuracy target. In source-specific slices of the same held-out split, ResNet50 scored 0.8457 accuracy / 0.7656 macro-F1 on HAM10000 and 0.6648 / 0.5228 on BCN20000. EfficientNet-B0 scored 0.8275 / 0.6109 on HAM10000 and 0.6540 / 0.5296 on BCN20000. These source-specific numbers are not independent external validations because both sources also appear in training.

Per-class recall is uneven. ResNet50 recall ranged from 0.393 for SCC (61 test examples) and 0.441 for dermatofibroma (34 examples) to 0.866 for melanocytic nevus (1,558 examples). EfficientNet-B0 recall ranged from 0.377 for SCC and 0.382 for dermatofibroma to 0.828 for melanocytic nevus. Refer to `results/expanded/training_report.md` and the model JSON files for complete per-class precision, recall, F1, support, confusion matrices, and source-level metrics.

## Checks

| Check | Result | Status |
|---|---|---|
| Dataset and split | HAM10000 plus the labeled BCN20000 training partition; 22,379 records after exact-byte duplicate handling; zero lesion-group overlap | PASS |
| ResNet50 and EfficientNet-B0 training | Eight epochs each; selected on validation macro-F1; held-out test metrics recorded in JSON and report | PASS |
| Model artifacts | FP16 checkpoints saved for both expanded models; prior seven-class checkpoints retained | PASS |
| API health and catalog | `/api/health`, `/api/models`, and `/api/site-data` returned HTTP 200; both expanded checkpoints were listed as available with eight classes | PASS |
| Multipart inference | Legacy ResNet50 returned seven classes; expanded ResNet50 and EfficientNet-B0 each returned eight classes, scores, and Grad-CAM fields | PASS |
| Frontend production build | `npm run build` completed successfully | PASS |
| PAD-UFES-20 review | CC BY 4.0 smartphone clinical-photo data source documented as a separate possible track; not mixed into dermoscopy model results | PASS |
| Permanent public deployment | No permanent public URL was created | NOT PUBLISHED |

## Interpretation limits

The 90% target was not achieved. The overall accuracy is a dataset-specific result on a lesion-grouped test partition drawn from the same two data sources as training. The marked HAM10000/BCN20000 score difference shows why a pooled score does not establish consistent cross-source performance. Exact-byte duplicate checks do not find all perceptual near-duplicates, and the source-specific slices are not independent hospital-level validation.

These classifiers cover eight represented dermoscopic labels. They are not validated for ordinary phone photos, arbitrary skin-lesion pictures, all lesion types, unseen populations, clinical diagnosis, or medical triage. PAD-UFES-20 is documented separately because it contains smartphone clinical images and a different six-category label set; no performance on that dataset has been measured here. Model confidence values are not calibrated medical probabilities. Raw HAM10000/BCN20000 images are excluded from the project archive, and HAM10000's CC BY-NC 4.0 restriction continues to apply to the combined project and derived-data use.
