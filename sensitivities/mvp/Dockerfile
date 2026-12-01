# -----------------------------------------------------------------------------
# Swap DV01 MVP - container image (optional way to run; see README.md).
#
# Build:  docker build -t swap-dv01-mvp .        (run from the mvp/ folder)
# Run:    docker compose up                      (recommended: keeps feedback)
#
# The image contains only the app code and its Python dependencies. No trade
# data is baked in; everything stays on the machine running the container.
# -----------------------------------------------------------------------------
FROM python:3.12-slim

# Quieter, more predictable Python/pip behaviour; no Streamlit usage telemetry.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true

WORKDIR /app

# Install dependencies first so this layer is cached when only code changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Unprivileged user that owns the app folder (and the feedback folder).
RUN useradd --create-home --uid 10001 appuser

# App code (what is excluded is listed in .dockerignore).
COPY --chown=appuser:appuser . .

# Feedback written by the app lives here; it is a volume so it survives
# container restarts and rebuilds.
RUN mkdir -p /app/app/feedback && chown -R appuser:appuser /app/app/feedback
VOLUME ["/app/app/feedback"]

USER appuser

EXPOSE 8501

# Streamlit exposes a health endpoint; use the Python stdlib so no curl is needed.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).status == 200 else 1)"

# 0.0.0.0 inside the container is needed for Docker port mapping; the compose
# file publishes the port on 127.0.0.1 only, so it is not reachable from the network.
CMD ["streamlit", "run", "app/main.py", "--server.address=0.0.0.0", "--server.port=8501"]
