# DermaLens AI website delivery checklist

## Public website foundation

- [x] Deliver a complete multi-page public-facing website rather than a small dashboard, with professional navigation, page-level content, footer, route states, and responsive desktop/tablet/mobile behavior.
- [x] Use the approved Micrograph Atelier direction: deep green `#254A46`, warm paper `#E9E0CF`, DM Sans, readable typography, specimen-label details, accessible hover/focus states, restrained motion, and a clear medical research disclaimer.
- [x] Provide a route manifest and crawler-facing sitemap/robots files for all public pages without inventing a public canonical URL.

## Landing page

- [x] Provide a polished hero with a strong headline, concise description, clear analysis and research CTAs, and a visual identity that immediately communicates skin-lesion image analysis.
- [x] Explain privacy-preserving learning, explainable AI, comparative deep learning, the problem, proposed solution, workflow, benefits, and the three-hospital collaboration model without sharing raw images.
- [x] Show research statistics only from the verified dataset/experiment artifacts and show explicit unavailable states for missing artifacts.
- [x] Include a results preview, disclaimer, navigation footer, project attribution, and useful links to the major pages.

## About the Research

- [x] Include background, motivation, problem statement, objectives, research questions, proposed methodology, reasons for federated learning, reasons for explainable AI, dataset/license information, references, and limitations.

## AI Skin Lesion Analysis

- [x] Provide a polished drag-and-drop/file upload flow with image preview, model selection, loading/success/error/reset states, and real checkpoint-backed inference.
- [x] Show the predicted class and every score supported by the selected seven- or eight-class checkpoint, with genuine Grad-CAM, preprocessing trace, and a dermoscopy-only scope disclaimer.

## Model Evaluation

- [x] Provide a dedicated comparison of MobileNetV2 using measured artifacts only.
- [x] Show accuracy, macro-F1, balanced accuracy, weighted-F1, available per-class precision/recall/F1, training time, comparison charts/table, and performance-versus-cost explanation.

## Federated Learning Laboratory

- [x] Show three simulated hospitals with actual non-IID client distributions, local training, model-update, server-aggregation, and global-distribution visuals.
- [x] Compare real FedAvg and FedAdam outputs, rounds, progress, and measured metrics while distinguishing completed experiments from explanatory simulation visuals.

## Explainable AI

- [x] Explain Grad-CAM clearly, show a genuine saved heatmap example and live analysis images, and never claim highlighted regions prove a diagnosis.

## Research Results

- [x] Show overall findings, centralized/federated comparisons, client-level results where available, limitations/threats to validity, and an exportable CSV table.

## Methodology and Dataset

- [x] Describe HAM10000 and BCN20000, label harmonization, lesion-grouped source-aware splitting, architectures, training setup, three-client Dirichlet partitioning, FedAvg/FedAdam, evaluation metrics, reproducibility, and both licenses.

## Documentation / References

- [x] Provide relevant papers, official HAM10000 / BCN20000 / ISIC sources, PyTorch and Flower references, methodology links, limitations, and ethical considerations.

## Verification and handoff

- [x] Verify the Vite frontend build, Python compile check, backend API health, route manifest, real checkpoint loading, real MobileNetV2 multipart image analysis, chart data responses, Grad-CAM asset serving, sitemap, robots, and launch instructions.
- [x] Preserve the original research project and document exactly what is included in the managed web project and what remains outside it.
- [ ] Run a full scripted browser click-through for every navigation link, tab, upload/reset/download control, and error state.
- [ ] Perform visual screenshot review at desktop, tablet, and mobile target viewports and smoke-test the published container/reverse proxy.
- [x] Publish a permanent public URL after the container checkpoint passes the managed hosting build; preview readiness is verified separately from publication.


## Permanent managed website publication
- [x] Publish this full-stack DermaLens project as a permanent website using its React interface, FastAPI inference API, and included trained model checkpoints; return a public URL only after the managed publication confirms success.
- [x] Configure the production container to build the React frontend from the committed lockfile, install CPU PyTorch dependencies, serve FastAPI and static frontend files together, and answer the unauthenticated `/api/health` readiness path.
- [x] Preserve the research-only framing and report actual held-out dermoscopy metrics without promising 90% accuracy or performance on arbitrary skin/phone photos.
