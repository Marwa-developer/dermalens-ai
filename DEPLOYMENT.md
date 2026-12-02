# Deployment

DermaLens is configured as a managed WebDev server project. The production container builds the React/Vite frontend from the committed npm lockfile, installs the pinned CPU PyTorch/torchvision runtime, and serves the built frontend and FastAPI inference API from one origin. The platform health check is `/api/health`; the container listens on `PORT` (default 3000).

The two large ResNet50 checkpoint files are stored in exact consecutive byte shards because the managed Git host limits a single file to 32 MiB. The API verifies each reconstructed file against its manifest size and SHA-256 digest before loading it from a temporary cache; the trained checkpoint bytes are not quantized or altered.

The image includes the trained MobileNetV2, ResNet50, and EfficientNet-B0 checkpoints, experiment results, and the small lesion-grouped split manifests used for the research views. It excludes raw image datasets and training virtual environments. Uploaded images are processed for inference and are not saved by the API.

This is a research platform, not a clinical diagnostic service. Its reported scores are dermoscopy-specific held-out measurements and do not establish accuracy for arbitrary skin or phone photos. The measured expanded ResNet50 test accuracy is 74.58% (balanced accuracy 63.72%, macro-F1 0.6218); EfficientNet-B0 test accuracy is 73.17% (balanced accuracy 61.16%, macro-F1 0.5906). Neither meets the earlier 90% target.

A successful managed publication is the authoritative production build and deployment verification.
