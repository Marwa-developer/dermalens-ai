# DermaLens AI — VS Code setup

This folder contains the React/Vite frontend, FastAPI backend, MobileNetV2 baseline, ResNet50 and EfficientNet-B0 training workflow, measured result artifacts, model checkpoints, Dockerfile, and documentation. The analysis page lists each checkpoint that is present.

## Run locally

```bash
npm install
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
npm run build
python -m uvicorn backend.main:APP --host 0.0.0.0 --port 3000
```

Open `http://localhost:3000`. The analyzer accepts JPG, PNG, and WebP images. It returns seven HAM10000 label scores and a Grad-CAM influence visualization for each available model. The output is not a diagnosis.

## Reproduce or retrain the added models

Install `requirements-training.txt`, download HAM10000 using `tools/download_ham10000.py`, then run `tools/train_comparative.py` and `tools/register_comparative_results.py`. The training script groups rows by lesion ID, selects models using validation macro-F1, and evaluates the held-out test set only after checkpoint selection. See `README.md` for the complete commands and license notes.

Raw HAM10000 images are intentionally excluded from the deployment archive and container. The dataset is non-commercial research material; do not use it or derived artifacts commercially without permission. This application is an experimental research prototype, not a medical diagnostic system.
