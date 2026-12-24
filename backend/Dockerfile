FROM python:3.12-slim AS base
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
COPY backend backend

# Reads uploaded documents. Much larger, because it holds the OCR and embedding libraries.
FROM base AS worker
COPY backend/requirements-models.txt backend/requirements-models.txt
RUN pip install --no-cache-dir -r backend/requirements-models.txt
# The models are downloaded here on first use; docker-compose.yml keeps the folder.
RUN mkdir /models && chown nobody /models
ENV HF_HOME=/models
USER nobody
CMD ["python", "-m", "backend.cases.run_worker"]

FROM base AS api
USER nobody
EXPOSE 8000
# One worker: the per-IP rate limit is counted in memory. Only Caddy can reach this port,
# so its X-Forwarded-For is trusted. Request lines hold link tokens and are not logged.
CMD ["uvicorn", "backend.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*", "--no-access-log"]
