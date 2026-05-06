# ──────────────────────────────────────────────
# Yield Prediction Service — Dockerfile
# Smart Agriculture Platform
# ──────────────────────────────────────────────

FROM python:3.11-slim

# Métadonnées
LABEL maintainer="Smart Agriculture Platform"
LABEL description="Microservice de prédiction du rendement agricole"
LABEL version="1.0.0"

# Variables d'environnement
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

# Répertoire de travail
WORKDIR /service

# Installation des dépendances système
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copie et installation des dépendances Python
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copie du code source
COPY app/ ./app/
COPY model/ ./model/
COPY data/ ./data/

# Création d'un utilisateur non-root pour la sécurité
RUN adduser --disabled-password --gecos "" appuser && \
    chown -R appuser:appuser /service
USER appuser

# Exposition du port
EXPOSE 8000

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Commande de démarrage
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
