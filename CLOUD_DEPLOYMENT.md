# Cloud Deployment

## Backend Deployment to Cloud Run

This file only covers backend deployment for now.

### Why your previous command failed

Your shell command broke because `--set-env-vars` must be followed by its full value on the same logical command. You pressed Enter right after:

```bash
--set-env-vars
```

So Bash treated the next line as a separate command.

To avoid that completely, use `--env-vars-file` instead of a giant inline env string.

---

## 1. Install and initialize Google Cloud CLI

```bash
sudo snap install google-cloud-cli --classic
```

Open a new terminal, then:

```bash
gcloud version
gcloud auth login
gcloud init
```

---

## 2. Set shell variables

Run these exactly:

```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"
export SERVICE="ultra-doc-intelligence-api"
export BUCKET="your-globally-unique-upload-bucket"
```

Then point gcloud to your project:

```bash
gcloud config set project "$PROJECT_ID"
```

If you do not want to export variables every time:

1. copy the example file:

```bash
cd "/home/swarajbari/Projects/TMS project"
cp .cloud.env.example .cloud.env
```

2. edit it:

```bash
nano .cloud.env
```

3. then in any new terminal:

```bash
cd "/home/swarajbari/Projects/TMS project"
source .cloud.env
```

---

## 3. Enable required Google Cloud APIs

```bash
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  firestore.googleapis.com \
  storage.googleapis.com
```

---

## 4. Create Firestore

Skip this step if Firestore already exists in the project.

```bash
gcloud firestore databases create --location="$REGION"
```

If you get an "already exists" style error here, that is fine. Move on.

---

## 5. Create the Cloud Storage bucket

Skip this step if the bucket already exists.

```bash
gcloud storage buckets create "gs://$BUCKET" \
  --location="$REGION" \
  --uniform-bucket-level-access
```

---

## 6. Prepare the Cloud Run env file

Go to the backend folder:

```bash
cd "/home/swarajbari/Projects/TMS project/backend"
```

Copy the example env file:

```bash
cp cloud-run.env.yaml.example cloud-run.env.yaml
```

Edit it:

```bash
nano cloud-run.env.yaml
```

Replace these values:

- `GOOGLE_CLOUD_PROJECT`
- `GCS_BUCKET`
- `GOOGLE_API_KEY`

Do not commit `cloud-run.env.yaml` if it contains your real API key.

---

## 7. Prefetch Docling artifacts locally

The backend Docker build no longer downloads Docling models from Hugging Face.
Instead, you populate `backend/docling_artifacts/` locally once, and Cloud Build uploads that directory as part of the build context.

Run:

```bash
cd "/home/swarajbari/Projects/TMS project/backend"
chmod +x prefetch_docling_artifacts.sh
./prefetch_docling_artifacts.sh
```

After it completes, `backend/docling_artifacts/` should contain downloaded model files and a sentinel file:

```bash
ls docling_artifacts
ls -a docling_artifacts | grep ".docling-artifacts-ready"
```

The downloaded model files are git-ignored, but they are still included in Cloud Build because [backend/.gcloudignore](/home/swarajbari/Projects/TMS%20project/backend/.gcloudignore) does not exclude them.

---

## 8. Deploy the backend to Cloud Run

Run this exact command from the `backend/` directory:

```bash
gcloud run deploy "$SERVICE" \
  --source . \
  --region "$REGION" \
  --allow-unauthenticated \
  --min-instances 0 \
  --max-instances 3 \
  --cpu 2 \
  --memory 2Gi \
  --timeout 900 \
  --env-vars-file cloud-run.env.yaml
```

This uses:

- `backend/Dockerfile`
- the code in `backend/app`
- the local files in `backend/docling_artifacts`
- the environment variables from `cloud-run.env.yaml`

### Easier option: use the deploy script

From the project root:

```bash
cd "/home/swarajbari/Projects/TMS project"
source .cloud.env
chmod +x backend/deploy_cloud_run.sh
./backend/deploy_cloud_run.sh
```

This does the same deploy, but you do not have to keep typing variables and the full `gcloud run deploy ...` command.

---

## 9. Get the backend URL

```bash
gcloud run services describe "$SERVICE" \
  --region "$REGION" \
  --format='value(status.url)'
```

Save that URL. You will need it for the frontend deployment later.

---

## 10. Quick health check

Replace `YOUR_CLOUD_RUN_URL` with the URL from the previous command.

```bash
curl "YOUR_CLOUD_RUN_URL/health"
```

Expected shape:

```json
{"status":"ok","environment":"cloud"}
```

---

## 11. Create the Firestore vector index

Firestore vector indexes are not manually "named" by you. You create them on fields within a collection group.

For this project:

- collection group: `tms_chunks`
- filter field: `metadata.document_id`
- vector field: `embedding`
- dimension: `768`

Because the app filters retrieval to a single uploaded document before vector search, you need a **composite vector index**.

Run:

```bash
gcloud firestore indexes composite create \
  --database="(default)" \
  --collection-group="tms_chunks" \
  --query-scope=COLLECTION \
  --field-config=field-path="metadata.document_id",order=ASCENDING \
  --field-config=field-path="embedding",vector-config='{"dimension":"768","flat":"{}"}'
```

Then list indexes:

```bash
gcloud firestore indexes composite list --database="(default)"
```

If Firestore later returns an error with a slightly different suggested command, use Firestore’s suggested command. That is the source of truth for your exact project/runtime behavior.

---

## 12. Common issues

### `gcloud: command not found`

Install the CLI:

```bash
sudo snap install google-cloud-cli --classic
```

Then open a new terminal.

### Firestore already exists

Ignore it and continue.

### Bucket already exists

Ignore it if it is your bucket in your project.

### Deploy fails because of missing permissions or billing

Cloud Run, Cloud Build, Firestore, and Cloud Storage require billing enabled on the GCP project.

### Deploy fails because of missing Docling artifacts

Run:

```bash
cd "/home/swarajbari/Projects/TMS project/backend"
./prefetch_docling_artifacts.sh
```

Then rerun the deploy command.

### Vector index errors later at runtime

Firestore vector search may require creating an index after first use. If that happens, the runtime error or Cloud logs should point to the missing index.

---

## 13. Notes on current backend behavior

Current endpoint behavior:

- `POST /upload` uploads the document and processes it immediately
- `POST /ask` performs retrieval, guardrails, and grounded answering
- `POST /extract` performs structured shipment extraction

So from the UI perspective, upload is already "upload + process".
