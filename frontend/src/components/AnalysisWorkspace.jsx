import { useState } from "react";
import { Link, useOutletContext } from "react-router-dom";
import { analyzeDocument } from "../api/client";
import AnalysisResults from "./AnalysisResults";
import FileUpload from "./FileUpload";

export default function AnalysisWorkspace({ mode }) {
  const {
    analysisResult,
    setAnalysisResult,
    backendStatus,
    refreshBackendStatus,
  } = useOutletContext();
  const [text, setText] = useState("");
  const [file, setFile] = useState(null);
  const [maxSentences, setMaxSentences] = useState(50);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState(null);
  const isTextMode = mode === "text";
  const hasInput = isTextMode ? Boolean(text.trim()) : Boolean(file);
  const pageResult =
    analysisResult?.inputMode === mode ? analysisResult : null;

  const handleFileSelect = (selectedFile) => {
    if (selectedFile && !/\.(txt|pdf)$/i.test(selectedFile.name)) {
      setFile(null);
      setAnalysisResult(null);
      setError("Choose a .txt or .pdf file. Other formats are not supported.");
      return;
    }
    setFile(selectedFile);
    setError(null);
    setAnalysisResult(null);
  };

  const handleAnalyze = async () => {
    const document = isTextMode
      ? new File([text], "pasted-requirements.txt", { type: "text/plain" })
      : file;

    if (!document || !backendStatus?.model_loaded) {
      if (!backendStatus?.model_loaded) {
        setError("The backend must report the trained RoBERTa model as ready.");
        void refreshBackendStatus();
      }
      return;
    }

    setIsAnalyzing(true);
    setError(null);
    setAnalysisResult(null);
    try {
      const result = await analyzeDocument(document, maxSentences);
      setAnalysisResult({ ...result, inputMode: mode });
    } catch (analysisError) {
      setError(analysisError.message);
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <section className="analysis-page">
      <header className="page-intro">
        <p className="eyebrow">
          {isTextMode ? "Direct input" : "Document processing"}
        </p>
        <h1 className="page-title">
          {isTextMode ? "Text Analysis" : "Document Upload"}
        </h1>
        <p className="page-description">
          {isTextMode
            ? "Paste SRS requirements and analyze each sentence with the loaded RoBERTa model."
            : "Upload a TXT or PDF SRS document. The backend extracts its sentences before classification."}
        </p>
      </header>

      <section className="analysis-card" aria-label="Analysis input">
        {isTextMode ? (
          <div className="text-entry">
            <label htmlFor="srs-text-input" className="text-entry-label">
              Requirements text
            </label>
            <textarea
              id="srs-text-input"
              className="text-entry-area"
              value={text}
              onChange={(event) => {
                setText(event.target.value);
                setError(null);
                setAnalysisResult(null);
              }}
              placeholder={
                "The system shall ...\nThe system must ..."
              }
              rows={9}
              disabled={isAnalyzing}
            />
            <p className="text-entry-hint">
              Text is submitted through the backend&apos;s existing TXT upload
              endpoint.
            </p>
          </div>
        ) : (
          <FileUpload
            file={file}
            onFileSelect={handleFileSelect}
            isAnalyzing={isAnalyzing}
          />
        )}

        {hasInput && (
          <div className="analysis-options">
            <label htmlFor="max-sentences-slider">
              Maximum sentences to analyze
            </label>
            <div className="analysis-slider-row">
              <input
                id="max-sentences-slider"
                type="range"
                min="1"
                max="500"
                value={maxSentences}
                onChange={(event) =>
                  setMaxSentences(Number(event.target.value))
                }
                disabled={isAnalyzing}
              />
              <output htmlFor="max-sentences-slider">{maxSentences}</output>
            </div>
          </div>
        )}

        {error && (
          <div className="status-message status-error" role="alert">
            {error}
          </div>
        )}

        {hasInput && (
          <button
            type="button"
            className="button button-primary analyze-action"
            onClick={handleAnalyze}
            disabled={isAnalyzing || !backendStatus?.model_loaded}
          >
            {isAnalyzing ? (
              <>
                <span className="spinner" aria-hidden="true" />
                Analyzing with RoBERTa…
              </>
            ) : (
              "Analyze with RoBERTa"
            )}
          </button>
        )}
        {isAnalyzing && (
          <p className="analysis-loading" role="status" aria-live="polite">
            Each sentence is being scored independently by the loaded model.
          </p>
        )}
      </section>

      {pageResult && (
        <section className="workspace-results">
          <div className="workspace-results-heading">
            <div>
              <p className="eyebrow">Completed analysis</p>
              <h2>Sentence predictions</h2>
            </div>
            <Link className="button button-secondary" to="/results">
              Open full results
            </Link>
          </div>
          <AnalysisResults result={pageResult} />
        </section>
      )}
    </section>
  );
}
