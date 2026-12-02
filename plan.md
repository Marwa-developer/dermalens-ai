# DermaLens AI Research Platform — implementation plan

## Product scope

Build a professional public-facing website for “Privacy-Preserving and Explainable Skin Lesion Classification Using Federated Learning and Deep Learning.” The existing Python research repository remains the source of truth for HAM10000 artifacts, model checkpoints, genuine inference, Grad-CAM, centralized metrics, and federated results. The new managed web project provides the public frontend and a small backend API that exposes only verified artifacts and live checkpoint inference.

## Visual direction

The selected direction is **Micrograph Atelier**, an approved tactile research-instrument aesthetic with restrained specimen-label details, warm paper tones, precise editorial typography, and a curious, rigorous tone rather than an alarming clinical one.

The design movement is editorial scientific illustration. Core principles are clarity before complexity, evidence before decoration, visible uncertainty, and respectful language without clinical promises. Deep green `#254A46` is the signature color, paired with warm paper `#E9E0CF`, mineral neutrals, and concise specimen-style labels. Preserve the existing split evidence bands, lab-style comparison tables, federated learning diagram, and restrained hover/focus interactions. Use DM Sans throughout, a distinctive lens-mark wordmark, and keep visual hierarchy calm and precise.

## Architecture

- `frontend/`: React + Vite single-page application with route-aware page rendering for nine public routes, responsive navigation, accessible controls, charts/diagrams rendered from real API data, and upload state handling.
- `backend/`: FastAPI API serving health, models, analysis, centralized comparison, federated lab data, methodology, references, and static frontend assets in production.
- `src/`: inference, Grad-CAM, model architecture, data, evaluation, federated-learning, and training modules used by the research workflows; `models/`, `results/`, and `data/splits/` provide the checkpoints, verified result artifacts, and small metadata manifests included with the site.
- `public/manus-routes.json`: complete public route manifest.
- `Dockerfile`: production container builds the frontend and runs FastAPI on the platform port.

## Route set

`/` landing page; `/research` About the Research; `/analyze` AI Skin Lesion Analysis; `/models` Model Evaluation; `/federated` Federated Learning Laboratory; `/explainability` Explainable AI; `/results` Research Results; `/methodology` Methodology and Dataset; `/references` Documentation / References.

## Data truth rules

All prediction responses come from the copied trained checkpoints and the existing inference/Grad-CAM implementation. All comparison values come from saved JSON/CSV result artifacts. Missing artifacts are shown as explicit unavailable states. The frontend never invents metrics, confidence values, or heatmaps. The API returns clear error messages for invalid image types, missing checkpoints, and inference failures.

## Delivery workflow

Implement the plan and TODO, run frontend build and type checks, run backend tests against real artifacts, start the managed preview on port 3000, verify route manifest and representative page responses, exercise the image-analysis API with a real test image, then save a checkpoint for publication. Publication remains separate from preview and will only be claimed after successful platform confirmation.
