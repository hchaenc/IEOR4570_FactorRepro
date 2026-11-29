# Owner: C. Cloud Run container. The app reads PORT and GOOGLE_CLOUD_PROJECT from the environment;
# Vertex AI calls use the service account's default credentials (no key files in the image).
# Runtime makes no data downloads: data/snapshots/ is copied into the image.
FROM python:3.12-slim

WORKDIR /app
ENV UV_PROJECT_ENVIRONMENT=/app/.venv UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv && uv sync --frozen --no-dev

COPY . .

# Graders wait up to 5 minutes per task; raise Cloud Run's request timeout too (see README "Deployment").
ENV PORT=8080
CMD ["uv", "run", "--no-dev", "app.py", "--host", "0.0.0.0"]
