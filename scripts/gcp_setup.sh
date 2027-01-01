#!/usr/bin/env bash
# One-time Google Cloud setup for the Deploy workflow, to run in Cloud Shell:
#     bash gcp_setup.sh <project-id>
# Enables the APIs, creates the Artifact Registry repository, a deployer service account
# with the three roles it needs, and a Workload Identity Federation provider that only
# trusts GitHub Actions runs of this repository. Prints the four values to store as GitHub
# repository variables. It creates no key and costs nothing by itself.
set -euo pipefail

PROJECT_ID="${1:?usage: bash gcp_setup.sh <project-id>}"
REGION="${REGION:-europe-west1}"
GITHUB_REPO="AssadikiZaid/nyc-taxi-demand-forecasting"
ACCOUNT="github-deployer"
SA="$ACCOUNT@$PROJECT_ID.iam.gserviceaccount.com"

gcloud config set project "$PROJECT_ID"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com

gcloud artifacts repositories create nyc-taxi --repository-format=docker \
  --location="$REGION" --description="NYC taxi forecasting API images" || true

gcloud iam service-accounts create "$ACCOUNT" --display-name="GitHub Actions deployer" || true
for role in roles/run.admin roles/artifactregistry.writer roles/iam.serviceAccountUser; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$SA" \
    --role="$role" --condition=None --quiet > /dev/null
done

gcloud iam workload-identity-pools create github --location=global \
  --display-name="GitHub Actions" || true
gcloud iam workload-identity-pools providers create-oidc github --location=global \
  --workload-identity-pool=github --issuer-uri="https://token.actions.githubusercontent.com" \
  --attribute-mapping="google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition="assertion.repository == '$GITHUB_REPO'" || true

PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
POOL="projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github"
gcloud iam service-accounts add-iam-policy-binding "$SA" --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/$POOL/attribute.repository/$GITHUB_REPO" \
  --quiet > /dev/null

cat <<VALUES

Done. Store these four values as GitHub repository variables
(Settings > Secrets and variables > Actions > Variables):

GCP_PROJECT_ID=$PROJECT_ID
GCP_REGION=$REGION
GCP_WIF_PROVIDER=$POOL/providers/github
GCP_SERVICE_ACCOUNT=$SA
VALUES
