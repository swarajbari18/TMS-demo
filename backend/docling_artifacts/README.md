Local Docling model artifacts live in this directory for Cloud Build uploads.

Populate it before deploying:

```bash
cd "/home/swarajbari/Projects/TMS project/backend"
chmod +x prefetch_docling_artifacts.sh
./prefetch_docling_artifacts.sh
```

The downloaded model files are intentionally git-ignored. Cloud Build will receive them from your local source tree because [backend/.gcloudignore](/home/swarajbari/Projects/TMS%20project/backend/.gcloudignore) does not exclude this directory.
