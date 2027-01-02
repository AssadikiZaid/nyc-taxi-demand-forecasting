# Deployment

Live service: <https://nyc-taxi-forecast-494g.onrender.com/> (interface at `/`, API
documentation at `/docs`).

The API runs on **Render**, which hosts Docker containers on a free instance type with no
payment method: 512 MB of memory, 0.1 CPU, an `onrender.com` address with HTTPS. A free
service goes to sleep after 15 minutes without traffic and takes about a minute to wake up
on the next request, which is fine for a demonstration.

Cloud Run was the first choice (it scales to zero and has a monthly free tier), but it
needs a billing account backed by a payment card, which this project avoids (D-025). The
image is a standard container listening on `$PORT`, so it would run on Cloud Run unchanged.

## How a deployment works

The **Deploy** workflow (`.github/workflows/deploy.yml`) runs on a version tag (`v*`) or by
hand from the Actions tab:

1. it builds the serving bundle from the `data` and `backtest-results` branches (the four
   fold models of the served LightGBM, the recent history with its features, the zone
   metadata and the backtest metrics);
2. it builds the image and tests it with a 512 MB memory limit, as on Render: health check
   and one full forecast;
3. it publishes the image on GitHub Container Registry as
   `ghcr.io/assadikizaid/nyc-taxi-forecast` (tags `latest` and the commit);
4. it calls Render's deploy hook, and Render pulls the new `latest` image.

The API keeps its memory use around 400 MB: the lag features are computed once when the
bundle is built, the history holds only the columns the model reads, and each forecast
only touches the rows of its 24 hours.

## One-time setup (about 5 minutes, free, no card)

1. Run the Deploy workflow once (Actions > Deploy > Run workflow) to publish the image.
2. On GitHub, open the package `nyc-taxi-forecast` (profile > Packages), then Package
   settings > Change visibility > Public, so that Render can pull it without credentials.
3. Sign up on render.com with the GitHub account, then New > Web Service > Existing image,
   image URL `ghcr.io/assadikizaid/nyc-taxi-forecast:latest`, instance type **Free**,
   region Frankfurt, and create the service. Render sets `PORT`, which the image uses.
4. In the service's Settings, copy the **Deploy Hook** URL and add it to the repository as
   the secret `RENDER_DEPLOY_HOOK` (Settings > Secrets and variables > Actions > New
   repository secret). From then on, every run of the Deploy workflow updates the service.
