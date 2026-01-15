
FROM python:3.11-slim

# Install minimal build deps required for some Python packages (adjust if you know you don't need them)
RUN apt-get update \
  && apt-get install -y --no-install-recommends \
       build-essential \
       gcc \
       libpq-dev \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Environment
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8080

# Copy only the files needed for pip install first (speed + better cache)
COPY requirements.txt /app/requirements.txt

# Install Python deps
RUN pip install --upgrade pip setuptools wheel \
 && pip install --no-cache-dir -r /app/requirements.txt

# Copy the application code
COPY . /app

# Create a non-root user and set ownership
RUN useradd --create-home --shell /bin/bash appuser \
 && chown -R appuser:appuser /app

USER appuser

CMD ["gunicorn", "app.main:app", "--bind", "0.0.0.0:8080", "--worker-class", "uvicorn.workers.UvicornWorker", "--workers", "1", "--timeout", "300"]
