.DEFAULT_GOAL := help
.PHONY: help setup setup-all doctor lint format test check data weather panel calendar base-table \
	quality-report summary pipeline eda backtest mlflow-ui bundle serve docker-build clean

# Optional dependency groups used by everyday commands (see pyproject.toml).
EXTRAS ?= --extra spark --extra models
RUN := uv run $(EXTRAS)

# Months processed by the data commands. Defaults to the development sample;
# use for example `make pipeline START=2023-01 END=2026-08` for the full period.
START ?= 2025-01
END ?= 2025-03

help: ## Show the available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

setup: ## Create the environment (core, Spark, dev tools) and install the git hooks
	uv sync $(EXTRAS)
	$(RUN) pre-commit install

setup-all: ## Same as setup, plus every optional group (models, deep learning, serving)
	uv sync --all-extras
	uv run --all-extras pre-commit install

doctor: ## Check that uv, Python 3.12, Java 17+, git and make are available
	@bash scripts/check_env.sh

lint: ## Check style and formatting without changing files
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format: ## Fix style and formatting in place
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

test: ## Run the test suite (Spark tests need Java)
	$(RUN) pytest

check: lint test ## Run lint and tests, as the CI does

data: ## Download the TLC files and the zone table for START..END (default 2025-01..2025-03)
	$(RUN) python -m taxi_forecast.ingestion.tlc --start $(START) --end $(END)

weather: ## Download the hourly Central Park weather for START..END (complete months are skipped)
	$(RUN) python -m taxi_forecast.ingestion.weather --start $(START) --end $(END)

# Months already built from the same raw file with the current rules are skipped;
# `make panel FORCE=1` rebuilds every month of START..END.
PANEL_FLAGS := $(if $(FORCE),,--skip-up-to-date)

panel: ## Build the zone x hour demand panel for START..END with PySpark (new months only)
	$(RUN) python -m taxi_forecast.pipeline.demand_hourly --start $(START) --end $(END) $(PANEL_FLAGS)

# The calendar is one small table; it always covers the period of configs/project.yaml
# plus one month, so that the hours being forecast are included.
calendar: ## Build the hourly calendar (holidays, weekdays, clock changes), a few seconds
	$(RUN) python -m taxi_forecast.features.calendar

base-table: ## Join demand, weather and calendar into one table per month for START..END
	$(RUN) python -m taxi_forecast.features.base_table --start $(START) --end $(END)

quality-report: ## Summarize the monthly quality reports into docs/data_quality.md
	$(RUN) python -m taxi_forecast.pipeline.quality_report

summary: ## Print an overview of the demand panel (offline, a few seconds)
	$(RUN) python -m taxi_forecast.pipeline.panel_summary

pipeline: data weather panel calendar base-table ## Run every data step for START..END in one go

eda: ## Run the exploratory notebook and refresh its figures in docs/figures/
	uv run $(EXTRAS) --extra eda jupyter nbconvert --to notebook --execute --inplace \
		notebooks/01_exploratory_analysis.ipynb

# Model scored by `make backtest`; see taxi_forecast.evaluation.backtest for the list.
MODEL ?= seasonal_naive

backtest: ## Score MODEL (default seasonal_naive) on the rolling-origin test year, log to MLflow
	$(RUN) python -m taxi_forecast.evaluation.backtest --model $(MODEL)

mlflow-ui: ## Open the MLflow interface on http://127.0.0.1:5000 (local store in data/mlflow)
	$(RUN) mlflow ui --backend-store-uri "sqlite:///$(abspath $(or $(TAXI_FORECAST_DATA_DIR),data))/mlflow/mlflow.db"

bundle: ## Fit the fold models of the champion and write the API bundle to data/serving/
	$(RUN) python -m taxi_forecast.evaluation.report
	$(RUN) python -m taxi_forecast.serving.bundle

serve: ## Run the forecasting API locally on http://127.0.0.1:8000 (needs `make bundle`)
	uv run --extra serve uvicorn taxi_forecast.serving.app:app --reload

docker-build: ## Build the API image (needs `make bundle`)
	docker build -f docker/Dockerfile -t nyc-taxi-forecast .

clean: ## Remove caches and build artifacts (keeps data and the environment)
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov build dist
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
