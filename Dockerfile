ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt .
COPY wheels /wheels
COPY sitecustomize.py ./sitecustomize.py

ARG WHEELS_DIR=""
RUN if [ -n "$WHEELS_DIR" ]; then \
      python3 -m pip install --no-index --find-links=/wheels --upgrade pip setuptools wheel && \
      python3 -m pip install --no-index --find-links=/wheels -r requirements.txt; \
    else \
      python3 -m pip install -r requirements.txt; \
    fi

COPY app ./app
RUN mkdir -p /app/data/uploads /app/data/chroma

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
