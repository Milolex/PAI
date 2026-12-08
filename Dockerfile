FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Instalar paquete con soporte semántico ONNX (CPU-only, sin PyTorch)
COPY pyproject.toml README.md main.py ./
COPY src ./src
COPY config/rules.json config/semantic_examples.json config/learned_examples.example.json ./config/

RUN pip install --upgrade pip && \
    pip install ".[semantic]" && \
    useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/.cache && \
    chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["ai-router"]
CMD ["--help"]
