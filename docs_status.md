# Implementation and execution status

## Verified dataset

The official HAM10000 image and metadata artifacts contain 10,015 metadata rows and 10,015 verified JPEG images across seven labels: `nv`, `mel`, `bkl`, `bcc`, `akiec`, `vasc`, and `df`. The inspection report records zero missing images, zero corrupt/unreadable images, zero duplicate image IDs, and complete `lesion_id` values.

The leakage-aware manifests contain 7,154 training images, 1,430 validation images, and 1,431 test images. Image IDs and lesion IDs are disjoint across the three manifests. Training rows are assigned to exactly three simulated hospitals with seed 42 and Dirichlet alpha 0.5; the regenerated assignment has zero cross-client lesion leakage.

## Selected model

MobileNetV2 is the only supported architecture. The centralized artifact uses the real HAM10000 training split, eight CPU epochs over all 7,154 training images, ImageNet initialization, batch size 32, and 128×128 inputs. Its held-out test accuracy is 0.7282, balanced accuracy 0.7467, macro-F1 0.6237, and weighted-F1 0.7468.

## Fresh federated experiments

FedAvg and FedAdam use the same three-client lesion-group-safe partition, one local epoch per round, batch size 32, 96×96 inputs, and three communication rounds. Floating trainable parameters use the selected aggregation strategy; integer buffers and BatchNorm running statistics use weighted aggregation. Non-finite states or metrics fail the run.

- FedAvg: final validation macro-F1 0.2311; held-out test accuracy 0.6785, balanced accuracy 0.2806, macro-F1 0.2416, weighted-F1 0.6219.
- FedAdam: final validation macro-F1 0.1742; held-out test accuracy 0.6981, balanced accuracy 0.2035, macro-F1 0.1970, weighted-F1 0.6065.

These are short CPU experiments under one configuration. The accuracy values must not be read without the lower balanced and macro-F1 values, especially under the imbalanced HAM10000 distribution.

## Explainability and application

A real Grad-CAM visualization was generated from the trained centralized MobileNetV2 checkpoint on a held-out HAM10000 image and saved as `results/figures/gradcam_mobilenet_v2_test_sample.png`. The FastAPI service exposes only MobileNetV2, real seven-class scores, preprocessing output, and Grad-CAM heatmap/overlay data. These are model-influence visualizations, not clinical explanations or diagnoses.

## Remaining limitations

The experiments are intentionally short CPU baselines because this environment has no CUDA GPU. The hospitals are simulated. Differential privacy, secure aggregation, calibration, external validation, clinical workflow evaluation, and prospective study are not implemented. No model output is a medical diagnosis.
