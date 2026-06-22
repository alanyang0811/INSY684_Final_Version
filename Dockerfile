FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/models/churn_model.joblib

WORKDIR /app

COPY requirements-runtime.txt .
RUN python -m pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements-runtime.txt

COPY src ./src
COPY templates ./templates
COPY static ./static
COPY rfm_*.csv ./
COPY models/churn_model.joblib ./models/churn_model.joblib

RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"

CMD ["python", "-m", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
