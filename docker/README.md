# Docker

`Dockerfile` builds the image of the forecasting API (`taxi_forecast.serving.app`). It is a
two-stage build: the first stage installs only the `serve` dependency group (FastAPI,
uvicorn, LightGBM) with uv from the lockfile, the second copies that environment and the
serving bundle into a slim Python image that runs as a non-root user. No Spark, Prophet,
Darts or PyTorch goes into it.

```bash
make bundle        # fit the fold models and write data/serving/
make docker-build  # docker build -f docker/Dockerfile -t nyc-taxi-forecast .
docker run -p 8080:8080 nyc-taxi-forecast
# then open http://localhost:8080/docs
```

The container listens on `$PORT` (8080 by default), as Cloud Run expects.
