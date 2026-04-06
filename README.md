# Ultra Doc-Intelligence

A logistics-document RAG POC for the AI Engineer test. The system lets a reviewer upload a PDF, DOCX, or TXT logistics document, ask grounded questions about it, inspect supporting source text, see a confidence score, and run structured shipment extraction.

## What it does

- Uploads and processes logistics documents such as rate confirmations, BOLs, shipment instructions, and invoices
- Parses and chunks documents with document-aware handling
- Stores embeddings in a local Chroma store for local runs
- Uses Firestore vector search for cloud deployment
- Answers questions only from document context
- Returns answer, sources, guardrail decision, and confidence score
- Extracts required shipment fields as JSON with nulls when missing

## Project structure

```text
backend/
  app/
    main.py
    config.py
    models/
    repositories/
    services/
frontend/
  src/
PROJECT_BRAINSTORM.md
```

## Architecture

### Backend

- FastAPI API with required endpoints:
  - `POST /upload`
  - `POST /ask`
  - `POST /extract`
- LangChain/LangGraph-based ingestion and retrieval flow
- Gemini embeddings and chat model integration
- Local/cloud backend switch:
  - local: local filesystem + local metadata JSON + Chroma
  - cloud: GCS + Firestore metadata + Firestore vector store

### Frontend

- React + Vite single-page UI
- Upload, ask, inspect sources, and run extraction

## Chunking strategy

The system does not treat logistics documents as plain prose.

### Loading

- Primary PDF/DOCX loader: `DoclingLoader`
- PDF fallback: `PyPDFLoader(mode="page")`
- DOCX fallback: `Docx2txtLoader`
- TXT: plain text into a LangChain `Document`

### Splitting

- If Docling returns markdown, the pipeline uses:
  - `MarkdownHeaderTextSplitter`
  - then `RecursiveCharacterTextSplitter`
- For fallback or plain text documents, it uses:
  - `RecursiveCharacterTextSplitter`

### Extra chunk families

In addition to normal text chunks, the system synthesizes:

- `field` chunks from key-value lines
- `table` chunks from table-like rows
- `page_summary` chunks from page-level evidence

This improves retrieval for field-heavy logistics documents.

## Retrieval method

The ask flow is a constrained LangGraph-style retrieval workflow.

### Retrieval pipeline

1. Normalize the question with logistics-aware alias expansion
2. Classify query type
3. Dense retrieval:
   - Chroma locally
   - Firestore vector search in cloud
4. Lexical retrieval with `BM25Retriever`
5. Fuse dense + lexical candidates with reciprocal-rank style scoring
6. Rerank with `FlashrankRerank`
7. Expand local neighbors for answer completeness
8. Grade evidence sufficiency
9. Rewrite once if retrieval is weak
10. Generate answer only from evidence

## Guardrails approach

The system includes practical hallucination guardrails.

- Refuses if no relevant evidence is retrieved
- Refuses if top evidence is below the rerank threshold
- Uses an LLM evidence sufficiency grader before answering
- Returns `Not found in document.` if the document does not support the answer
- Returns guardrail decision:
  - `answered`
  - `not_found_in_document`
  - `low_confidence_refusal`

## Confidence scoring method

The confidence score is heuristic and explainable:

`confidence = 0.35 * retrieval + 0.30 * rerank + 0.20 * evidence_agreement + 0.15 * coverage`

Where:

- `retrieval`: dense retrieval strength
- `rerank`: reranker score or fused retrieval strength
- `evidence_agreement`: number of cited chunks supporting the answer
- `coverage`: model-reported answer coverage

Labels:

- `high` for `>= 0.80`
- `medium` for `0.60 - 0.79`
- `low` below that

## Structured extraction

The extraction path is separate from QA.

Required fields:

- `shipment_id`
- `shipper`
- `consignee`
- `pickup_datetime`
- `delivery_datetime`
- `equipment_type`
- `mode`
- `rate`
- `currency`
- `weight`
- `carrier_name`

Approach:

1. Harvest field-specific candidate evidence with heuristics
2. Retrieve extra field evidence using retrieval queries
3. Run Gemini structured extraction with JSON schema mode
4. Normalize dates, rate/currency, and weight
5. Return nulls for missing values

## Local run

### Backend

1. Create a virtual environment
2. Install dependencies
3. Copy `backend/.env.example` to `backend/.env`
4. Set `GOOGLE_API_KEY`
5. Run the API

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
set -a
source .env
set +a
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

The UI will be available at `http://localhost:5173`.

## Cloud deployment

### Backend

- Build and deploy `backend/Dockerfile` to Cloud Run
- Configure:
  - `APP_ENV=cloud`
  - `VECTOR_BACKEND=firestore`
  - `METADATA_BACKEND=firestore`
  - `STORAGE_BACKEND=gcs`
  - `GOOGLE_API_KEY`
  - `GOOGLE_CLOUD_PROJECT`
  - `GCS_BUCKET`

### Frontend

- Run `npm run build` in `frontend/`
- Deploy `frontend/dist` with Firebase Hosting

## Failure cases

- Low-quality scanned PDFs may still need OCR beyond current parsing fallbacks
- Firestore vector search may expose less score detail than local Chroma, so cloud confidence uses reranker and coverage more heavily
- Very messy tables may need stronger table-specific parsing
- If the document uses unusual carrier terminology, extraction may miss fields unless the prompt or field hints are expanded

## Improvement ideas

- Add OCR fallback for scanned PDFs
- Add field-level provenance in extraction response
- Add evaluation scripts with sample logistics question sets
- Add query-time metadata boosting by detected document type
- Add better table parsing and row/header linking
- Replace heuristic confidence with calibrated score logging over a validation set
- Support batch document uploads and cross-document retrieval

## Practical engineering judgment behind this build

This is intentionally not a generic chat agent. It is a controlled, logistics-document RAG system. The main quality bets are:

- structure-preserving ingestion
- multi-representation chunking
- hybrid retrieval
- reranking
- refusal over bluffing

That is the right tradeoff for this test.
