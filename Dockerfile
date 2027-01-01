FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install --upgrade pip && pip install -r requirements.txt

COPY ml ./ml
COPY services ./services
COPY migrations ./migrations
COPY alembic.ini ./alembic.ini
COPY mobile_BILSTM_model.h5 ./mobile_BILSTM_model.h5

EXPOSE 8000
CMD ["sh", "-c", "uvicorn services.api.main:app --host ${HOST:-0.0.0.0} --port ${PORT:-8000}"]
