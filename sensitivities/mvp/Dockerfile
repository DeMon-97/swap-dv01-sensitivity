# -----------------------------------------------------------------------------
# Swap DV01 MVP - container image (optional way to run; see README.md).
#
# Build:  docker build -t swap-dv01-mvp .        (run from the mvp/ folder)
# Run:    docker compose up
#
# Set APP_ACCESS_CODE to make browsers ask for an access code (see README.md).
# The image contains only the app code and its Python dependencies. No trade
# data is baked in; everything stays on the machine running the container.
# -----------------------------------------------------------------------------
FROM python:3.12-slim

# Quieter, more predictable Python/pip behaviour.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so this layer is cached when only code changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Unprivileged user that owns the app folder.
RUN useradd --create-home --uid 10001 appuser

# App code (what is excluded is listed in .dockerignore).
COPY --chown=appuser:appuser . .

USER appuser

EXPOSE 8501

# The server exposes /healthz; use the Python stdlib so no curl is needed.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/healthz', timeout=4).status == 200 else 1)"

# 0.0.0.0 inside the container is needed for Docker port mapping; the compose
# file publishes the port on 127.0.0.1 only, so it is not reachable from the network.
CMD ["python", "-m", "uvicorn", "web.server:app", "--host", "0.0.0.0", "--port", "8501"]
