# FinalApproach: one Streamlit process. Run ONE replica only: local Qdrant
# (Mem0) locks its folder and the chat stores are local SQLite files.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATA_DIR=/data \
    MEM0_DIR=/data/.mem0 \
    RATE_LIMIT_REQUIRE_REDIS=true

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN chmod +x scripts/entrypoint.sh && mkdir -p /data

EXPOSE 8501

ENTRYPOINT ["/app/scripts/entrypoint.sh"]
