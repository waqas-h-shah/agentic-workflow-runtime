FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATABASE_PATH=/data/runtime.db \
    HTTP_ALLOW_NETWORK=false

WORKDIR /app

RUN useradd --create-home --uid 10001 runtime

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && mkdir -p /data \
    && chown -R runtime:runtime /app /data

USER runtime
EXPOSE 8000
VOLUME ["/data"]

CMD ["agentic-runtime", "serve", "--host", "0.0.0.0", "--port", "8000"]
