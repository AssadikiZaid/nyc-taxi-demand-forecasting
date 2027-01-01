# Image of the forecasting API. Two stages: the first installs the `serve` dependency group
# (FastAPI, uvicorn, LightGBM) into a virtual environment, the second copies only that
# environment and the serving bundle, without Spark, Prophet, Darts or PyTorch.
#
# Build from the repository root, after `make bundle`:
#     docker build -f docker/Dockerfile -t nyc-taxi-forecast .

FROM python:3.12-slim AS build
RUN pip install --no-cache-dir uv==0.11.32
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project --extra serve
COPY src ./src
RUN uv sync --locked --no-dev --no-editable --extra serve

FROM python:3.12-slim
# LightGBM needs the OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY data/serving /app/bundle
ENV PATH="/app/.venv/bin:$PATH" TAXI_FORECAST_BUNDLE=/app/bundle PORT=8080
USER app
EXPOSE 8080
# Cloud Run sets PORT; default 8080 elsewhere.
CMD ["sh", "-c", "exec uvicorn taxi_forecast.serving.app:app --host 0.0.0.0 --port ${PORT}"]
