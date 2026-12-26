# сборка образа MlFlow
FROM ghcr.io/astral-sh/uv:python3.12-trixie-slim
RUN --mount=type=cache,target=/root/.cache/uv \
    UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=5 uv pip install --system mlflow==3.19.0 psycopg2-binary==2.9.11 boto3==1.40.76
RUN useradd --create-home --uid 10001 tracker
USER tracker
WORKDIR /home/tracker
