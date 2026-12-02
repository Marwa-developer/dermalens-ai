# Methodology

## Datasets and labels

The legacy experiments use the original 10,015-image HAM10000 dataset with its seven labels: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, and `vasc`. Its source records are under CC BY-NC 4.0, so attribution and non-commercial terms apply.

The expanded experiments add the labeled 12,413-image training portion of BCN20000. Its 6,533-image official challenge test portion has no released diagnostic labels and is not scored. BCN20000 contributes eight categories, including SCC, which HAM10000 does not include. For the shared output, BCN20000's `AK` maps to HAM10000's coarser `akiec` category; it does not mean the source diagnoses are identical. The model output contains eight classes: those seven HAM10000 labels plus `scc`.

Dataset acquisition, license terms, source citations, and class mapping are recorded in `docs-sources.md` and `data/README.md`. The combined pipeline checks exact SHA-256 file identities, removes byte-identical duplicate records, prefixes lesion IDs by dataset source, and groups each source-specific lesion before splitting. Exact hashes do not detect all visually near-identical images.

## Leakage-aware splits

Each training workflow creates deterministic train, validation, and test manifests grouped by lesion identifier. No lesion group may cross partitions. The combined workflow stratifies using source-and-diagnosis groups where possible, and records split size and class/source counts in `data/splits/ham_bcn_grouped/split_report.json`. The test partition is held back from checkpoint selection. The source-specific test metrics describe held-out lesions from the same sources that contribute training examples; they are not independent external validation.

## Centralized models

The retained seven-class HAM10000 runs include MobileNetV2, ResNet50, and EfficientNet-B0. The expanded training script adds eight-class ResNet50 and EfficientNet-B0 initialized from ImageNet weights. Inputs are resized to 224 × 224, converted to RGB, normalized with ImageNet channel statistics, and augmented during training with flips, small rotations, and mild color adjustments. The workflow uses AdamW, label-smoothed cross-entropy, capped inverse-square-root class weights, validation macro-F1 checkpoint selection, and early stopping. Final weights use float16 storage.

Expanded run configurations, per-epoch history, split/source/class counts, confusion matrices, overall held-out scores, and source-specific scores are stored under `results/expanded/`. See `results/expanded/training_report.md` after a complete run. The report includes accuracy but also macro-F1, balanced accuracy, weighted-F1, and per-class scores to show the effect of class imbalance and rare-class support.

## Three-client federated simulation

The existing partitioner draws per-class lesion-group proportions from a Dirichlet distribution with seed 42 and alpha 0.5, then assigns each lesion to one of three simulated clients. These are simulated data custodians, not real hospitals. Each client trains MobileNetV2 on its own HAM10000 partition; FedAvg and FedAdam are measured for three communication rounds with one local epoch per round. The simulation does not implement differential privacy, secure aggregation, or encryption, and it is separate from the expanded centralized training.

## Inference and explainability

The API preserves seven-output legacy checkpoints and supports eight-output combined checkpoints. Each selected checkpoint returns scores for its own trained categories. Grad-CAM uses an architecture-specific final convolutional block; it is an influence visualization, not a clinically validated lesion mask or diagnostic explanation.

All current image models are trained on dermoscopic datasets. Their scores do not establish performance on ordinary clinical/phone photos, other image modalities, arbitrary skin lesions, new populations, or devices. The BCN20000 unknown/OOD test category cannot be evaluated because its ground-truth labels are withheld. These models are not calibrated, clinically validated, or suitable for diagnosis, triage, or reassurance. No accuracy threshold or guarantee is claimed.
