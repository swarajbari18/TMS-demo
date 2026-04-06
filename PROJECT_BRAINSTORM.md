# Ultra Doc-Intelligence Scratchpad

## 0. Working Goal

Build a POC AI system for logistics documents that:

- uploads PDF / DOCX / TXT
- parses and chunks intelligently
- answers grounded questions with sources and confidence
- refuses when evidence is weak
- extracts shipment fields as JSON with nulls for missing values
- exposes `POST /upload`, `POST /ask`, `POST /extract`
- has a minimal usable UI

This is not a generic chatbot. It is a document-grounded assistant for TMS workflows.

---

## 1. What We Should Optimize For

- Grounding quality over agent complexity
- Reliability over fancy orchestration
- Source visibility over long answers
- Strong handling of semi-structured logistics forms
- Fast enough for demo use
- Clean architecture that reads as practical engineering judgment

What would embarrass us in front of a hiring manager:

- pure vector similarity with no reranking
- hallucinated answers with no refusal path
- treating forms like generic essays
- no provenance for extracted fields
- adding a full autonomous agent when a controlled graph would work better

---

## 2. Core Product Judgment

### We should **not** build an open-ended "agent".

The LangGraph agentic RAG reference is useful, but only partially.

Useful concepts from the LangGraph reference:

- graph/state machine instead of an opaque chain
- conditional branching
- retrieval relevance grading
- question rewrite only when retrieval is weak

What we should **not** copy directly:

- letting the agent decide whether retrieval is needed
- free-form tool calling
- a conversational general-purpose assistant pattern

Reason:

- every answer in this project must be grounded in uploaded documents
- the system should always retrieve
- the system should be deterministic and easy to explain

Recommended framing:

> "We use a constrained LangGraph-style retrieval workflow, not a generic autonomous agent."

That sounds strong and is the right technical call.

---

## 3. Best Architecture Direction

## Recommended stack

- Frontend: React + Vite
- UI hosting: Firebase Hosting
- Backend: FastAPI on Cloud Run
- File storage: Google Cloud Storage
- Metadata + chunk records + job state: Firestore
- Vector index: Firestore vector search
- Orchestration: lightweight graph/state machine in Python

## Local run requirement

- Local backend: same FastAPI app
- Local file storage: local filesystem
- Local metadata: SQLite or local JSON for dev is acceptable
- Local vector index: Chroma with persistence on disk
- Cloud vector index: Firestore vector store

Why this stack:

- very easy to host and demo
- Python is best for document parsing and structured extraction
- Cloud Run handles file-processing dependencies better than Firebase Functions
- Firebase Hosting keeps UI deployment simple
- Firestore vector search is enough for a POC with per-document retrieval

Important note:

- We are not choosing this because it is the most "pure AI" stack.
- We are choosing it because it is demo-friendly, hosted, practical, and good enough for the test.

---

## 3A. Concrete LangChain / LangGraph Methods We Will Use

This section is the implementation map. It answers "which LangChain methods/classes are we actually going to code with?"

## Core packages

- `langchain`
- `langchain-core`
- `langgraph`
- `langchain-community`
- `langchain-text-splitters`
- `langchain-google-genai`
- `langchain-google-firestore`
- `langchain-chroma`
- `langchain-docling`

Optional support packages:

- `rank_bm25`
- `flashrank`
- `docx2txt`
- `pypdf`

## Parsing / loading

### Primary PDF + DOCX loader

- `DoclingLoader` from `langchain_docling.loader`

Why:

- LangChain’s Docling integration explicitly supports PDF and DOCX and preserves layout/tables better than plain text extraction
- the docs describe it as suitable for "document-native grounding"

How we will use it:

- for PDF and DOCX, first try `DoclingLoader`
- preferred mode: `ExportType.MARKDOWN` when we want structure-preserving markdown
- alternative mode: `ExportType.DOC_CHUNKS` when Docling’s own chunk boundaries look good on forms/tables

Code shape:

```python
from langchain_docling.loader import DoclingLoader, ExportType

loader = DoclingLoader(
    file_path=file_path,
    export_type=ExportType.MARKDOWN,
)
docs = loader.load()
```

### PDF fallback loader

- `PyPDFLoader` from `langchain_community.document_loaders`

Why:

- lightweight fallback
- page metadata is directly supported
- LangChain docs show `mode="page"` and `mode="single"`

How we will use it:

- fallback when Docling fails
- default fallback mode: `mode="page"` so we preserve page numbers
- optional OCR/image extraction path only for bad scanned PDFs

Code shape:

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(file_path, mode="page")
docs = loader.load()
```

### DOCX fallback loader

- `Docx2txtLoader` from `langchain_community.document_loaders`

Why:

- simple local dependency story
- good enough fallback if Docling is not available for a specific environment

Code shape:

```python
from langchain_community.document_loaders import Docx2txtLoader

loader = Docx2txtLoader(file_path)
docs = loader.load()
```

### TXT ingestion

- for `.txt`, we can keep it simple and wrap file contents into a LangChain `Document`

Why:

- TXT does not need heavy parsing
- adding a complex loader gives little value

Code shape:

```python
from langchain_core.documents import Document

text = Path(file_path).read_text(encoding="utf-8", errors="ignore")
docs = [Document(page_content=text, metadata={"source": file_path})]
```

## Chunking

### Primary structure-first strategy

- `MarkdownHeaderTextSplitter`
- then `RecursiveCharacterTextSplitter.split_documents(...)`

Why:

- LangChain docs explicitly recommend `RecursiveCharacterTextSplitter` as the default general splitter
- LangChain docs also show `MarkdownHeaderTextSplitter` followed by `split_documents` to preserve section metadata and then apply overlap within sections
- this matches our need for structure-preserving chunking on parsed logistics docs

How we will use it:

- if `DoclingLoader(export_type=ExportType.MARKDOWN)` is used:
  - split first by markdown headers
  - then split oversized sections recursively

Code shape:

```python
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

md_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ],
    strip_headers=False,
)

section_docs = []
for doc in docs:
    section_docs.extend(md_splitter.split_text(doc.page_content))

chunk_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=120,
)

chunks = chunk_splitter.split_documents(section_docs)
```

### Fallback generic strategy

- `RecursiveCharacterTextSplitter`

Why:

- best default for generic text according to LangChain docs
- appropriate for TXT and fallback PDF/DOCX extraction

Code shape:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=120,
)
chunks = splitter.split_documents(docs)
```

### Extra chunk families we create ourselves

LangChain gives us the core `Document` abstraction, so after loading we will synthesize extra `Document` objects for:

- key-value chunks
- table-row chunks
- page summary chunks

Why:

- this is where product-specific quality comes from
- LangChain handles them cleanly because they are just additional `Document` objects with metadata

## Embeddings

- `GoogleGenerativeAIEmbeddings` from `langchain_google_genai`

Why:

- official LangChain Gemini integration
- current docs support `models/text-embedding-004`
- docs explicitly support reduced dimensionality with `output_dimensionality`
- LangChain automatically uses retrieval-oriented task types for `embed_documents` and `embed_query`

Decision:

- use `model="models/text-embedding-004"`
- use `output_dimensionality=768`

Why 768:

- good storage/latency tradeoff
- aligns with our earlier design target

Code shape:

```python
from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004",
    output_dimensionality=768,
)
```

## Vector stores

### Local mode

- `Chroma` from `langchain_chroma`

Why:

- LangChain docs show persistent local storage with `persist_directory`
- fulfills the "runnable locally" requirement cleanly

Code shape:

```python
from langchain_chroma import Chroma

vector_store = Chroma(
    collection_name="tms_chunks",
    embedding_function=embeddings,
    persist_directory="./data/chroma",
)
```

### Cloud mode

- `FirestoreVectorStore` from `langchain_google_firestore`

Why:

- direct LangChain integration for Firestore vector search
- supports `from_documents`, `similarity_search`, `max_marginal_relevance_search`
- supports filters, which is important because queries should stay scoped to one uploaded document

Code shape:

```python
from langchain_google_firestore import FirestoreVectorStore

vector_store = FirestoreVectorStore(
    collection="tms_chunks",
    embedding=embeddings,
)
```

### Backend switch design

We should hide this behind a tiny adapter:

- `VectorStoreProvider(mode="local" | "cloud")`

So the rest of the app uses one interface:

- `add_documents`
- `similarity_search_with_score`
- `as_retriever`

This keeps local and cloud behavior aligned.

## Retrieval methods

### Dense retrieval

- `similarity_search`
- `similarity_search_with_score`
- `max_marginal_relevance_search`

Why:

- LangChain supports these directly on the chosen vector stores
- MMR is useful to avoid near-duplicate chunks

Use:

- initial semantic recall from vector store
- prefer MMR in the main ask flow

### Lexical retrieval

- `BM25Retriever.from_documents(...)`

Why:

- exact wording matters for rates, IDs, abbreviations, and field labels
- this gives us a local lexical retriever over the already-parsed document chunks

Code shape:

```python
from langchain_community.retrievers import BM25Retriever

bm25 = BM25Retriever.from_documents(chunks, k=8)
docs = bm25.invoke(question)
```

### Reranking / compression

- `ContextualCompressionRetriever`
- `FlashrankRerank`

Why:

- official LangChain integration exists
- FlashRank is lightweight and local-friendly
- this is the best practical reranking option for a locally runnable test project

Code shape:

```python
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank

compressor = FlashrankRerank()
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=dense_retriever,
)
reranked_docs = compression_retriever.invoke(question)
```

Important note:

- we should rerank the fused dense + BM25 candidate set, not only the dense set
- if LangChain’s retriever wrappers make fusion awkward, do the fusion manually and use FlashRank on the merged candidates

## LLM methods

- `ChatGoogleGenerativeAI` from `langchain_google_genai`

Use cases:

- answer generation
- evidence sufficiency grading
- optional query rewrite
- structured extraction

Why:

- one provider for both embeddings and chat
- official structured output support in LangChain docs

### Structured extraction

- use `.with_structured_output(..., method="json_schema")`

Why:

- LangChain docs say `json_schema` is the recommended structured-output method for better reliability
- this is exactly what we want for required shipment JSON extraction

Code shape:

```python
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
structured_llm = llm.with_structured_output(
    schema=ShipmentExtraction.model_json_schema(),
    method="json_schema",
)
result = structured_llm.invoke(prompt)
```

### Answer generation

- plain `llm.invoke(...)` with a tightly constrained grounding prompt

Why:

- we need explicit control over prompt, citations, and refusal logic
- a generic RetrievalQA wrapper is less appropriate than a controlled pipeline here

## LangGraph orchestration

- `StateGraph`
- conditional edges

What we will not use:

- `ToolNode`
- `tools_condition`
- an LLM deciding whether retrieval is needed

Why:

- this app should always retrieve
- we want a deterministic graph, not an open-ended agent loop

### Planned graph

- `normalize_question`
- `retrieve_candidates`
- `grade_evidence`
- conditional:
  - if weak -> `rewrite_question`
  - else -> `generate_answer`
- `generate_answer`

Code shape:

```python
from langgraph.graph import StateGraph, START, END

workflow = StateGraph(AskState)
workflow.add_node("normalize_question", normalize_question)
workflow.add_node("retrieve_candidates", retrieve_candidates)
workflow.add_node("grade_evidence", grade_evidence)
workflow.add_node("rewrite_question", rewrite_question)
workflow.add_node("generate_answer", generate_answer)
```

This keeps the useful part of the agentic-RAG tutorial:

- grade
- rewrite
- conditional routing

without inheriting the unnecessary "decide whether to retrieve" behavior.

## Cloud vs local implementation policy

Same methods across both environments:

- same loaders
- same chunking
- same embeddings
- same reranking
- same LLM prompts

Only this changes:

- local vector backend = `Chroma`
- cloud vector backend = `FirestoreVectorStore`

That is the correct portability boundary.

---

## 4. Most Important Design Choice

### Do not treat logistics documents as plain paragraphs.

These documents are often:

- forms
- key-value layouts
- tables
- repeated abbreviations
- page-based documents with headers and blocks

So the retrieval layer should index **multiple document representations**:

- normal text chunks
- field-like key-value chunks
- table-row chunks
- section/page summary chunks

This is probably the single biggest quality improvement over a naive RAG build.

Benefits:

- "What is the carrier rate?" hits a field chunk directly
- "When is pickup scheduled?" can hit a datetime field or a table row
- "Who is the consignee?" can hit normalized key-value text instead of relying on vague semantic similarity

---

## 5. Concepts We Should Use

## A. Layout-aware parsing

How:

- PDF: use a layout-aware parser and preserve page number, block boundaries, tables, and headings
- DOCX: extract paragraphs, tables, and headings
- TXT: plain-text loader with line grouping

Why:

- better chunks
- better source snippets
- better field extraction

Benefit:

- improves both QA and structured extraction

Notes:

- This is where the `rizuna_RAG` reference matters conceptually: PDF handling matters a lot more than generic text splitting.
- We should not copy its current pipeline directly.

## B. Multi-representation indexing

How:

- create one chunk stream for narrative text
- create one chunk stream for key-value lines
- create one chunk stream for table rows
- attach metadata: `document_id`, `page`, `chunk_type`, `section_title`, `document_type`

Why:

- logistics questions are often field-oriented, not paragraph-oriented

Benefit:

- large relevance gain on short form documents

## C. Domain-aware normalization

How:

- normalize terms like:
  - pickup = PU
  - delivery = DEL
  - consignee = receiver / delivery location
  - shipper = consignor / pickup location
  - carrier rate = linehaul / agreed rate / freight rate
  - equipment type = trailer type / equipment
- normalize dates, currency, weights, phone-like tokens, IDs

Why:

- logistics docs use abbreviations and inconsistent wording

Benefit:

- better retrieval recall
- better extraction accuracy

## D. Hybrid retrieval

How:

- dense retrieval from Firestore vector index
- lexical scoring over that document's chunks in memory
- reciprocal-rank fusion or weighted fusion

Why:

- semantic search alone misses exact labels, IDs, abbreviations, and monetary values

Benefit:

- much more robust retrieval on operational documents

## E. Reranking

How:

- rerank top candidates using a cross-encoder or LLM-based relevance grader
- prefer chunk types that directly answer the field-style question

Why:

- first-stage retrieval is about recall
- reranking is where answer relevance gets cleaned up

Benefit:

- large quality jump with relatively low complexity

## F. Neighbor / parent expansion

How:

- after selecting a top atomic chunk, attach neighboring chunks or the parent section/page block

Why:

- field answers may need nearby context
- table rows often need the header row or surrounding lines

Benefit:

- answer completeness without retrieving a huge context window

## G. Evidence sufficiency grading

How:

- grade whether the retrieved evidence is enough to answer
- if not enough, either rewrite once and retry or return "Not found in document"

Why:

- prevents bluffing

Benefit:

- stronger guardrails

## H. Structured extraction as a separate pipeline

How:

- do not route extraction through the normal QA answer path
- use schema-constrained extraction
- combine heuristics + LLM extraction + source attribution

Why:

- extraction is a different task from answering a question

Benefit:

- cleaner code and better accuracy

---

## 6. What the Retrieval Graph Should Actually Look Like

## Ask flow

1. Receive `document_id` and question
2. Normalize the question using domain synonyms and deterministic cleanup
3. Classify query shape:
   - direct field lookup
   - table lookup
   - general question
4. Retrieve candidates:
   - dense top-k
   - lexical top-k
5. Fuse and rerank candidates
6. Expand with neighbor/parent evidence
7. Grade evidence sufficiency
8. If insufficient:
   - optionally rewrite once
   - retrieve again
   - if still insufficient, refuse
9. If sufficient:
   - generate concise grounded answer
   - return answer + sources + confidence

## Extract flow

1. Load parsed document artifacts
2. Run document-type classifier
3. Prefill easy fields with heuristics and regex
4. Run schema-constrained LLM extraction over selected evidence
5. Validate dates, amounts, currency, weight formats
6. Fill missing values with `null`
7. Return JSON

This is "agentic enough" without becoming noisy or fragile.

---

## 7. What We Can Borrow From Recent RAG Research

## 1. Use reranking, not just vector top-k

Reason:

- research and practitioner evidence both point to reranking as one of the highest-ROI quality upgrades

Use here:

- rerank top 20 fused candidates to top 5 evidence items

Benefit:

- answers are more precise and less embarrassing

## 2. Use evidence selection, not context dumping

Reason:

- more chunks can hurt

Use here:

- pass only the smallest sufficient evidence set into answer generation

Benefit:

- fewer hard negatives
- clearer sources

## 3. Use rewrite only when retrieval is weak

Reason:

- query rewriting helps hard queries, but should not be always-on

Use here:

- one rewrite attempt when evidence sufficiency is low

Benefit:

- better recall without unnecessary complexity

## 4. Use multi-hop behavior only where needed

Reason:

- some queries require connecting multiple evidence points

Use here:

- allow the answer node to cite multiple chunks when needed
- do not build a full research agent

Benefit:

- better grounded synthesis on compound questions

## 5. Evaluate retrieval directly

Reason:

- synthetic answer quality alone can hide retrieval failures

Use here:

- build a small logistics evaluation set and inspect retrieval hit quality

Benefit:

- stronger README and better engineering story

---

## 8. Best Guardrail Strategy

We need simple, explainable guardrails.

Recommended guardrails:

- refuse if top reranked evidence is below threshold
- refuse if evidence sufficiency grader says context is inadequate
- answer only from cited chunks
- return "Not found in document" when evidence is missing

Do not overcomplicate with "AI safety framework" language. Keep it practical.

Good answer contract:

- `answer`
- `sources`
- `confidence_score`
- `confidence_label`
- `guardrail_decision`

Example `guardrail_decision` values:

- `answered`
- `not_found_in_document`
- `low_confidence_refusal`

---

## 9. Confidence Score Design

The confidence score should be heuristic and explainable.

Recommended components:

- retrieval confidence
- reranker confidence
- evidence agreement
- answer coverage

### Proposed formula

`confidence = 0.35 * retrieval + 0.30 * rerank + 0.20 * evidence_agreement + 0.15 * coverage`

Where:

- `retrieval`: normalized similarity / fusion strength of top chunks
- `rerank`: normalized top reranker score and margin over next candidates
- `evidence_agreement`: whether multiple retrieved chunks support the same answer
- `coverage`: whether answer tokens are backed by source spans / key fields

Operational thresholds:

- `>= 0.80`: High
- `0.60 - 0.79`: Medium
- `< 0.60`: Low

Low confidence behavior:

- if below threshold, refuse or say not found

This is not perfect calibration, but it is defensible and easy to explain in the README.

---

## 10. Structured Extraction Strategy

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

Recommended strategy:

### Stage 1: deterministic candidate harvesting

- regex for IDs
- money and currency parsing
- datetime parsing
- weight parsing
- keyword windows around known field labels

### Stage 2: schema-constrained LLM extraction

- send compact document evidence
- require exact JSON schema
- allow `null`
- require source attribution internally

### Stage 3: validation and cleanup

- normalize datetime format
- normalize currency
- ensure rate is numeric when possible
- ensure nulls instead of guesses

Why this is strong:

- heuristics improve precision
- LLM handles layout variation
- schema + null policy reduces hallucination

---

## 11. Document-Type Awareness

We should classify the uploaded document into a likely type:

- rate confirmation
- bill of lading
- shipment instructions
- invoice
- unknown

How:

- first use filename + keyword heuristics
- then LLM fallback if uncertain

Why:

- document types have different field distributions

Benefit:

- better extraction prompts
- better retrieval boosts

Example:

- if doc is invoice, boost chunks around totals, billing parties, invoice number
- if doc is BOL, boost shipper/consignee/weight/equipment sections

---

## 12. UI Plan

UI only needs to be clean and usable.

Required screens/components:

- upload panel
- document status / parsed metadata
- ask-question panel
- answer card
- source evidence viewer
- structured extraction viewer

Good UX touches:

- show detected document type
- show confidence badge
- show source page numbers
- show "why refused" when refusal happens

We should not spend time on visual polish before retrieval quality works.

---

## 13. Suggested API Shapes

## `POST /upload`

Input:

- multipart file upload

Output:

- `document_id`
- `filename`
- `document_type`
- `status`
- optional chunk count

## `POST /ask`

Input:

- `document_id`
- `question`

Output:

- `answer`
- `sources`
- `confidence_score`
- `confidence_label`
- `guardrail_decision`

## `POST /extract`

Input:

- `document_id`

Output:

- structured shipment JSON
- optional field-level provenance if we want a stronger demo

---

## 14. Implementation Phases

## Phase 1: foundation

- backend skeleton
- upload endpoint
- storage integration
- parsing pipeline
- chunk persistence

## Phase 2: retrieval

- embeddings
- vector indexing
- lexical scoring
- fused retrieval
- reranking

## Phase 3: answering and guardrails

- evidence sufficiency grader
- answer generator
- refusal path
- confidence scoring

## Phase 4: extraction

- schema
- heuristic harvesters
- LLM extraction
- validators

## Phase 5: UI and deployment

- upload flow
- QA flow
- extraction flow
- deployment
- README

---

## 15. What We Should Probably Reuse vs Replace From `rizuna_RAG`

Useful reference ideas:

- separate ingestion from retrieval
- PDF-specific handling matters
- chunk metadata matters

What to replace:

- local CLI UX
- local ObjectBox storage
- generic OCR-first approach for every document
- current parsing/chunking assumptions
- pure vector-style retrieval

Bottom line:

- use `rizuna_RAG` as a reference for modular decomposition
- do not use it as the final system design

---

## 16. Risks and Mitigations

## Risk: PDF extraction is messy

Mitigation:

- preserve page/block metadata
- fall back to OCR only when text extraction is poor

## Risk: Firestore vector search alone is not enough

Mitigation:

- add in-memory lexical scoring per document
- rerank aggressively

## Risk: LLM extraction guesses missing fields

Mitigation:

- strict null policy
- field validators
- provenance checks

## Risk: demo latency

Mitigation:

- preprocess on upload
- keep question-time retrieval lean
- rerank only a small candidate set

---

## 17. Final Recommendation

### Build a **controlled, document-aware, hybrid RAG system** with:

- layout-aware parsing
- multi-representation chunks
- domain normalization
- dense + lexical retrieval
- reranking
- evidence sufficiency grading
- conservative refusal
- heuristic + schema-constrained extraction

### Do not build:

- a generic multi-tool agent
- a pure vector search demo
- an answerer without explicit source evidence

This plan is practical, modern, and defensible.

It uses the right ideas from agentic RAG and recent retrieval research without turning the project into an overengineered science experiment.

---

## 18. Strong README Story

The project narrative should be:

> "This system is optimized for logistics documents, which are semi-structured and field-heavy. Instead of a naive semantic-search chatbot, it combines layout-aware parsing, multi-representation chunking, hybrid retrieval, reranking, and evidence-based guardrails. The result is a grounded assistant that can answer document questions, cite supporting text, and refuse when the document does not support an answer."

That is the right story.

---

## 19. Immediate Next Build Plan

1. Lock the stack and project skeleton
2. Implement upload + parsing + chunk storage
3. Define chunk schema and metadata model
4. Implement hybrid retrieval and reranking
5. Implement answer generation + refusal + confidence
6. Implement structured extraction
7. Build minimal UI
8. Add evaluation examples and README

---

## 20. Reference Links

LangGraph / LangChain:

- LangGraph agentic RAG reference given by user: `https://docs.langchain.com/oss/python/langgraph/agentic-rag.md`
- LangChain RAG docs: `https://docs.langchain.com/oss/python/langchain/rag`
- LangChain llms.txt index: `https://docs.langchain.com/llms.txt`
- Firestore vector store docs: `https://docs.langchain.com/oss/python/integrations/vectorstores/google_firestore`
- Text splitters docs: `https://docs.langchain.com/oss/python/integrations/splitters`
- Document loaders docs: `https://docs.langchain.com/oss/python/integrations/document_loaders`
- Google integrations overview: `https://docs.langchain.com/oss/python/integrations/providers/google`
- Docling loader docs: `https://docs.langchain.com/oss/python/integrations/document_loaders/docling`
- Chroma docs: `https://docs.langchain.com/oss/python/integrations/providers/chroma`
- Google chat model docs: `https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai`
- Microsoft Word loader docs: `https://docs.langchain.com/oss/python/integrations/document_loaders/microsoft_word`

Recent research / evaluation references informing this plan:

- Long-Context LLMs Meet RAG: `https://arxiv.org/abs/2410.05983`
- TREC RAG 2025 proceedings: `https://pages.nist.gov/trec-browser/trec34/rag/proceedings/`
- Q-PRM: `https://aclanthology.org/2025.findings-emnlp.817/`
- Query-level robustness in RAG: `https://aclanthology.org/2025.gem-1.38/`
- HopRAG: `https://aclanthology.org/2025.findings-acl.97/`
- DRAG: `https://aclanthology.org/2025.acl-long.1346/`
- Evidence Tree Search: `https://aclanthology.org/2025.acl-long.1175/`
- Astute RAG: `https://aclanthology.org/2025.acl-long.1476/`
- RPO: `https://aclanthology.org/2025.acl-long.261/`
- Reality Check on Context Utilisation for RAG: `https://aclanthology.org/2025.acl-long.968/`

Practitioner references informing this plan:

- Anthropic Contextual Retrieval: `https://www.anthropic.com/research/contextual-retrieval`
- Weaviate late chunking: `https://weaviate.io/blog/late-chunking`
