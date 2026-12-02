# DermaLens AI Research Platform

DermaLens is a research prototype for dermoscopic skin-lesion image classification, model comparison, Grad-CAM inspection, and federated-learning experiments. It preserves the original seven-class HAM10000 MobileNetV2, ResNet50, and EfficientNet-B0 checkpoints and adds a reproducible eight-class training path that combines labeled HAM10000 and BCN20000 images for ResNet50 and EfficientNet-B0. The expanded models and measured results are documented in `results/expanded/` after training completes.

The supplied federated result artifacts cover MobileNetV2 only: FedAvg and FedAdam are measured for three simulated clients. No verified ResNet50 or EfficientNet-B0 federated result files are included.

**Scope matters:** the models are trained on dermoscopic images from these datasets. They are not validated for arbitrary skin photographs, phone photos, all lesion types, other imaging modalities, or general clinical use. They are not medical devices and must not be used to diagnose, triage, reassure, or rule out disease. No 90% accuracy target is guaranteed; report the held-out test metrics, class-level results, and source-specific results instead.

## Datasets, labels, and licenses

HAM10000 contains 10,015 dermatoscopic images and seven source labels: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, and `vasc`. Its records are licensed CC BY-NC 4.0. BCN20000 contributes 12,413 diagnosis-labeled training images from a different hospital cohort and uses CC BY 4.0. Its official 6,533-image test partition does not release diagnostic labels and is not scored here. BCN20000's eight labels include SCC, a category absent from HAM10000.

The shared output contains eight categories: `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`, and `scc`. BCN20000's `AK` label is coarsely mapped to HAM10000's `akiec` group; that harmonization is imperfect and is described in `docs-sources.md`. A combined-source experiment checks exact SHA-256 duplicate image bytes, prefixes lesion IDs by source, and keeps every source-specific lesion within one split. Exact-hash checks cannot detect every near-identical image. The combined project still inherits HAM10000's non-commercial restriction; cite both dataset sources and follow their licenses. Raw images are excluded from the downloadable project archive.

PAD-UFES-20 was reviewed as a CC BY 4.0 smartphone clinical-photo dataset, but it is not mixed into these dermoscopy-trained models. It has different acquisition conditions and six diagnosis categories, so it needs its own patient-grouped training and smartphone-photo evaluation before making claims about phone images. See `docs-sources.md` for the source links and the label/provenance caveats.

See `docs-sources.md` for dataset papers, attribution, license terms, and overlap/generalization evidence.

## Download data

Install training dependencies, then retrieve HAM10000 and the labeled BCN20000 training partition:

```bash
python3 -m venv .venv-training
.venv-training/bin/python -m pip install --upgrade pip
.venv-training/bin/python -m pip install -r requirements-training-cpu.txt
.venv-training/bin/python tools/download_ham10000.py --output data/raw --workers 16
.venv-training/bin/python tools/download_bcn20000.py --output data/raw/bcn20000
```

The BCN20000 downloader fetches its official CSV and image archive from Figshare, checks the archive's published MD5, extracts the labeled training images, and writes attribution metadata. The official unlabeled/hidden-label test archive is not downloaded or used for score claims.

## Train the original HAM10000 baselines

```bash
.venv-training/bin/python tools/train_comparative.py \
  --metadata data/raw/HAM10000_metadata.csv \
  --image-dir data/raw/images \
  --models resnet50 efficientnet_b0 \
  --epochs 12 --patience 4 --batch-size 16
.venv-training/bin/python tools/register_comparative_results.py
```

These are the prior seven-class HAM10000-only runs. Their held-out lesion-grouped accuracy was 82.53% for ResNet50 and 82.60% for EfficientNet-B0; see `results/comparative/training_report.md` for macro-F1, balanced accuracy, and per-class metrics.

## Train the expanded eight-class models

```bash
.venv-training/bin/python tools/train_bcn_expanded.py \
  --models resnet50 efficientnet_b0 \
  --epochs 8 --patience 3 --batch-size 16 --workers 4
.venv-training/bin/python tools/register_bcn_expanded_results.py
```

The script merges the two labeled datasets, performs an exact-byte SHA-256 duplicate check, creates deterministic lesion-grouped train/validation/test manifests, selects weights by validation macro-F1, and evaluates the held-out test partition overall and separately by source. Results are written to `results/expanded/training_report.md`, `results/expanded/*_bcn20000.json`, and the website comparison artifacts. The held-out source-specific partitions are not independent external validation because examples from each source are used in training. Training time and final metrics depend on the hardware and random seed.

**Measured result for the included run:** ResNet50 achieved 74.58% held-out accuracy, 63.72% balanced accuracy, and 0.6218 macro-F1. EfficientNet-B0 achieved 73.17% accuracy, 61.16% balanced accuracy, and 0.5906 macro-F1. Neither met the 90% accuracy target. In the same lesion-grouped test split, ResNet50 accuracy was 84.57% on HAM10000 versus 66.48% on BCN20000; EfficientNet-B0 was 82.75% versus 65.40%. This source gap cautions against treating the combined score as broad generalization. See `results/expanded/training_report.md` for per-class and full source-specific metrics.

## Run the website and API

Start the API and frontend in separate terminals during local development:

```bash
npm install
npm run build
.venv-training/bin/python -m pip install -r backend/requirements.txt
# Terminal 1: API
.venv-training/bin/python -m uvicorn backend.main:APP --host 0.0.0.0 --port 8000
# Terminal 2: Vite frontend
npm run dev -- --host 0.0.0.0 --port 3000
```

Open `http://localhost:3000`. Vite proxies `/api` requests to the FastAPI service on port 8000. `/api/models` reports which checkpoints are present and how many classes each model supports. The analysis workspace only lists available checkpoints. Legacy checkpoints return seven scores; expanded combined-source checkpoints return eight. Model output scores are not calibrated clinical probabilities. Grad-CAM is an influence visualization, not a lesion mask or proof of diagnosis.

## Project verification and limitations

Use `VERIFICATION_REPORT.md` for the current checked build, inference, and API status. Accuracy is only one measure. Inspect macro-F1, balanced accuracy, per-class recall, class support, confusion matrices, and each dataset source separately. The models have no external clinical validation, calibration study, prospective evaluation, or evidence for arbitrary skin photographs. If a lesion is concerning, changing, painful, bleeding, or persistent, seek advice from a qualified clinician rather than relying on this research prototype.

## References

- Tschandl P, Rosendahl C, Kittler H. “The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.” *Scientific Data* 2018. [Harvard Dataverse record](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T).
- Hernández-Pérez C, Combalia M, Podlipnik S, et al. “BCN20000: Dermoscopic Lesions in the Wild.” *Scientific Data* 2024. [Dataset paper](https://www.nature.com/articles/s41597-024-03387-w) · [Figshare files](https://api.figshare.com/v2/articles/24140028).
- Pacheco AGC, et al. “PAD-UFES-20: a skin lesion dataset composed of patient data and clinical images collected from smartphones.” *Data in Brief* 2020. [Primary data descriptor](https://pmc.ncbi.nlm.nih.gov/articles/PMC7479321/) · [Mendeley Data record and CC BY 4.0 terms](https://data.mendeley.com/datasets/zr7vgbcyr2/1).
- Cassidy B, et al. “Analysis of the ISIC image datasets: Usage, benchmarks and recommendations.” [PMC article](https://pmc.ncbi.nlm.nih.gov/articles/PMC7150512/).
