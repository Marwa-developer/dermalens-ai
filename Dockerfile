FROM node:22.13.1-bookworm-slim AS frontend-build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend ./frontend
COPY vite.config.js ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2
WORKDIR /app
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.5.1+cpu torchvision==0.20.1+cpu
COPY backend/requirements-production.txt ./backend/requirements-production.txt
RUN python -m pip install --no-cache-dir -r backend/requirements-production.txt
COPY backend ./backend
COPY src ./src
COPY models ./models
COPY weights ./weights
COPY results ./results
COPY data/splits ./data/splits
COPY methodology.md docs-sources.md ./
COPY --from=frontend-build /app/frontend/dist ./frontend/dist
EXPOSE 3000
CMD ["sh", "-c", "exec uvicorn backend.main:APP --host 0.0.0.0 --port ${PORT:-3000}"]
