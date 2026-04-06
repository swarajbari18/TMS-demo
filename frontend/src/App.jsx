import { useMemo, useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const initialUpload = {
  document_id: "",
  filename: "",
  document_type: "",
  status: "",
  chunk_count: 0,
  parse_strategy: "",
};

const initialAsk = {
  answer: "",
  sources: [],
  confidence_score: 0,
  confidence_label: "low",
  guardrail_decision: "",
  normalized_question: "",
};

const initialExtraction = {
  shipment_id: null,
  shipper: null,
  consignee: null,
  pickup_datetime: null,
  delivery_datetime: null,
  equipment_type: null,
  mode: null,
  rate: null,
  currency: null,
  weight: null,
  carrier_name: null,
};

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploadState, setUploadState] = useState(initialUpload);
  const [question, setQuestion] = useState("");
  const [askState, setAskState] = useState(initialAsk);
  const [extractionState, setExtractionState] = useState(initialExtraction);
  const [busy, setBusy] = useState({ upload: false, ask: false, extract: false });
  const [error, setError] = useState("");

  const hasDocument = Boolean(uploadState.document_id);
  const confidenceClass = useMemo(
    () => `badge badge-${askState.confidence_label || "low"}`,
    [askState.confidence_label],
  );

  async function handleUpload(event) {
    event.preventDefault();
    if (!selectedFile) {
      setError("Choose a document first.");
      return;
    }

    setBusy((state) => ({ ...state, upload: true }));
    setError("");
    setAskState(initialAsk);
    setExtractionState(initialExtraction);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch(`${API_BASE_URL}/upload`, {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Upload failed.");
      }
      setUploadState(data);
    } catch (uploadError) {
      setError(uploadError.message);
    } finally {
      setBusy((state) => ({ ...state, upload: false }));
    }
  }

  async function handleAsk(event) {
    event.preventDefault();
    if (!hasDocument || !question.trim()) {
      setError("Upload a document and enter a question.");
      return;
    }

    setBusy((state) => ({ ...state, ask: true }));
    setError("");

    try {
      const response = await fetch(`${API_BASE_URL}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_id: uploadState.document_id,
          question,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Question answering failed.");
      }
      setAskState(data);
    } catch (askError) {
      setError(askError.message);
    } finally {
      setBusy((state) => ({ ...state, ask: false }));
    }
  }

  async function handleExtract() {
    if (!hasDocument) {
      setError("Upload a document first.");
      return;
    }

    setBusy((state) => ({ ...state, extract: true }));
    setError("");

    try {
      const response = await fetch(`${API_BASE_URL}/extract`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          document_id: uploadState.document_id,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Extraction failed.");
      }
      setExtractionState(data);
    } catch (extractError) {
      setError(extractError.message);
    } finally {
      setBusy((state) => ({ ...state, extract: false }));
    }
  }

  return (
    <div className="shell">
      <header className="hero">
        <div>
          <p className="eyebrow">AI Engineer Test POC</p>
          <h1>Ultra Doc-Intelligence</h1>
          <p className="hero-copy">
            Upload a logistics document, ask grounded questions, inspect source evidence, and run
            structured shipment extraction.
          </p>
        </div>
        <div className="hero-aside">
          <div className="hero-metric">
            <span>Vector backend</span>
            <strong>Chroma local / Firestore cloud</strong>
          </div>
          <div className="hero-metric">
            <span>Guardrail</span>
            <strong>Evidence grading + refusal</strong>
          </div>
        </div>
      </header>

      {error ? <div className="alert">{error}</div> : null}

      <main className="grid">
        <section className="card">
          <div className="card-header">
            <h2>1. Upload Document</h2>
            <span className="card-note">Upload + process</span>
          </div>
          <form onSubmit={handleUpload} className="stack">
            <label className="file-drop">
              <span>{selectedFile ? selectedFile.name : "Choose a logistics document"}</span>
              <input
                type="file"
                accept=".pdf,.docx,.txt"
                onChange={(event) => setSelectedFile(event.target.files?.[0] || null)}
              />
            </label>
            <button className="button" type="submit" disabled={busy.upload}>
              {busy.upload ? "Uploading and processing..." : "Upload and Process"}
            </button>
          </form>

          <div className="detail-list">
            <Detail label="Document ID" value={uploadState.document_id || "Not uploaded"} />
            <Detail label="Filename" value={uploadState.filename || "-"} />
            <Detail label="Detected type" value={uploadState.document_type || "-"} />
            <Detail label="Chunk count" value={String(uploadState.chunk_count || "-")} />
            <Detail label="Parse strategy" value={uploadState.parse_strategy || "-"} />
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <h2>2. Ask Questions</h2>
            <span className="card-note">Grounded RAG only</span>
          </div>
          <form onSubmit={handleAsk} className="stack">
            <textarea
              rows="4"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="What is the carrier rate? When is pickup scheduled? Who is the consignee?"
            />
            <button className="button" type="submit" disabled={!hasDocument || busy.ask}>
              {busy.ask ? "Searching..." : "Ask"}
            </button>
          </form>

          <div className="answer-panel">
            <div className="answer-meta">
              <span className={confidenceClass}>{askState.confidence_label}</span>
              <span className="muted">
                Confidence: {typeof askState.confidence_score === "number"
                  ? askState.confidence_score.toFixed(3)
                  : "-"}
              </span>
              <span className="muted">{askState.guardrail_decision || "No answer yet"}</span>
            </div>

            <div className="answer-spotlight">
              <div className="answer-heading-row">
                <h3>Answer</h3>
                {askState.answer ? (
                  <span className="answer-status">
                    {askState.guardrail_decision === "answered" ? "Grounded answer" : "Guardrail response"}
                  </span>
                ) : null}
              </div>
              <p className="answer-text">{askState.answer || "Ask a question to see the answer."}</p>
            </div>

            {askState.normalized_question ? (
              <div className="normalized-box">
                <h3>Normalized question</h3>
                <p>{askState.normalized_question}</p>
              </div>
            ) : null}

            <div className="sources">
              <h3>Sources</h3>
              {askState.sources?.length ? (
                askState.sources.map((source) => (
                  <article className="source-card" key={source.chunk_id}>
                    <div className="source-meta">
                      <span>{source.chunk_type}</span>
                      <span>{source.page ? `Page ${source.page}` : "Page n/a"}</span>
                      <span>{source.section_title || "Unsectioned"}</span>
                      <span>{typeof source.score === "number" ? source.score.toFixed(3) : "-"}</span>
                    </div>
                    <p>{source.text}</p>
                  </article>
                ))
              ) : (
                <p className="muted">No source snippets yet.</p>
              )}
            </div>
          </div>
        </section>

        <section className="card card-wide">
          <div className="card-header">
            <h2>3. Structured Extraction</h2>
            <span className="card-note">Shipment JSON</span>
          </div>
          <div className="stack">
            <button className="button" type="button" onClick={handleExtract} disabled={!hasDocument || busy.extract}>
              {busy.extract ? "Extracting..." : "Run Extraction"}
            </button>
            <pre className="json-box">{JSON.stringify(extractionState, null, 2)}</pre>
          </div>
        </section>
      </main>
    </div>
  );
}

function Detail({ label, value }) {
  return (
    <div className="detail-item">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

export default App;
