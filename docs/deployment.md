# Deployment to Cloud Run

The API runs on Google Cloud Run: a container that starts on the first request and scales
to zero when idle, so a demo like this one stays within the free tier. The **Deploy**
workflow (`.github/workflows/deploy.yml`) builds the serving bundle from the `data` and
`backtest-results` branches, builds the Docker image, pushes it to Artifact Registry and
deploys it. It runs when a version tag (`v*`) is pushed, or by hand from the Actions tab.

GitHub authenticates to Google Cloud with **Workload Identity Federation**: each run
exchanges its short-lived GitHub OIDC token for short-lived Google credentials. No service
account key exists, so none can leak, and the provider only trusts runs of this repository.

## One-time setup (about 20 minutes)

1. **Project and billing.** In the Google Cloud console, create a project (for example
   `nyc-taxi-forecast`) and link it to a billing account. Cloud Run, Artifact Registry and
   Workload Identity Federation cost nothing at this scale, but Cloud Run needs billing
   enabled.
2. **Budget alert.** Billing > Budgets & alerts > Create budget: scope the new project, a
   monthly budget of 5 USD, alerts at 50 %, 90 % and 100 %. It sends an email before any
   real cost.
3. **Setup script.** Open Cloud Shell (the `>_` icon at the top of the console), upload
   `scripts/gcp_setup.sh` or paste it, then run `bash gcp_setup.sh <project-id>`. It enables
   the APIs, creates the `nyc-taxi` image repository in `europe-west1`, the
   `github-deployer` service account with three roles (Cloud Run admin, Artifact Registry
   writer, service account user) and the identity provider.
4. **GitHub variables.** The script prints four values; add each one under the repository's
   Settings > Secrets and variables > Actions > Variables: `GCP_PROJECT_ID`, `GCP_REGION`,
   `GCP_WIF_PROVIDER`, `GCP_SERVICE_ACCOUNT`. They are identifiers, not secrets.
5. **First deployment.** Actions > Deploy > Run workflow. The summary of the run shows the
   public URL of the service; `/` is the web interface and `/docs` the API documentation.

## Service settings

One instance at most two, 1 vCPU and 1 GiB of memory, scaled to zero when idle, public
(no authentication), region `europe-west1`. The image holds the four fold models of the
served LightGBM, the recent history of the 50 zones and the zone shapes; it does not read
any external data at run time.
