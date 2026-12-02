import { useCallback, useEffect, useState } from "react";
import {
  BrowserRouter,
  Link,
  NavLink,
  Outlet,
  Route,
  Routes,
  useOutletContext,
} from "react-router-dom";
import { checkHealth } from "./api/client";
import Footer from "./components/Footer";
import AnalysisWorkspace from "./components/AnalysisWorkspace";
import AnalysisResults from "./components/AnalysisResults";
import HomePage from "./pages/HomePage";
import LabelGuide from "./components/LabelGuide";
import "./index.css";

function AppLayout() {
  const [backendStatus, setBackendStatus] = useState(null);
  const [backendError, setBackendError] = useState(null);
  const [isCheckingBackend, setIsCheckingBackend] = useState(true);
  const [analysisResult, setAnalysisResult] = useState(null);

  const refreshBackendStatus = useCallback(async () => {
    setIsCheckingBackend(true);
    setBackendError(null);
    try {
      setBackendStatus(await checkHealth());
    } catch (error) {
      setBackendStatus(null);
      setBackendError(error.message);
    } finally {
      setIsCheckingBackend(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    const pollBackendStatus = async () => {
      try {
        const status = await checkHealth();
        if (active) {
          setBackendStatus(status);
          setBackendError(null);
        }
      } catch (error) {
        if (active) {
          setBackendStatus(null);
          setBackendError(error.message);
        }
      } finally {
        if (active) setIsCheckingBackend(false);
      }
    };

    void pollBackendStatus();
    const intervalId = window.setInterval(pollBackendStatus, 15000);
    return () => {
      active = false;
      window.clearInterval(intervalId);
    };
  }, []);

  const outletContext = {
    analysisResult,
    setAnalysisResult,
    backendStatus,
    refreshBackendStatus,
  };

  return (
    <div className="site-shell">
      <header className="site-header">
        <Link className="brand" to="/" aria-label="SRS Ambiguity Detector home">
          <span className="brand-mark" aria-hidden="true">
            A
          </span>
          <span>
            <strong>ReqClarity</strong>
            <small>SRS ambiguity analysis</small>
          </span>
        </Link>
        <nav className="site-nav" aria-label="Main navigation">
          <NavLink to="/" end>
            Home
          </NavLink>
          <NavLink to="/text-analysis">Text Analysis</NavLink>
          <NavLink to="/document-upload">Document Upload</NavLink>
          <NavLink to="/results">Analysis Results</NavLink>
          <NavLink to="/label-guide">Label Guide</NavLink>
        </nav>
      </header>

      <div
        className={`service-status ${
          backendError
            ? "service-status-error"
            : backendStatus?.model_loaded
              ? "service-status-ready"
              : "service-status-pending"
        }`}
        role="status"
        aria-live="polite"
      >
        <span className="service-status-dot" aria-hidden="true" />
        <span>
          {backendError
            ? backendError
            : backendStatus?.model_loaded
              ? "Backend connected · RoBERTa model ready"
              : backendStatus
                ? "Backend available · RoBERTa model not loaded"
                : "Connecting to the local analysis backend…"}
        </span>
        {(backendError || (backendStatus && !backendStatus.model_loaded)) && (
          <button
            type="button"
            className="service-retry"
            onClick={refreshBackendStatus}
            disabled={isCheckingBackend}
          >
            {isCheckingBackend ? "Checking…" : "Retry"}
          </button>
        )}
      </div>

      <main className="page-container">
        <Outlet context={outletContext} />
      </main>
      <Footer />
    </div>
  );
}

function ResultsPage() {
  const { analysisResult } = useOutletContext();

  if (!analysisResult) {
    return (
      <section className="empty-state">
        <p className="eyebrow">No analysis yet</p>
        <h1 className="page-title">Your results will appear here</h1>
        <p className="page-description">
          Analyze pasted requirements or upload a TXT/PDF document first.
        </p>
        <div className="empty-state-actions">
          <Link className="button button-primary" to="/text-analysis">
            Analyze text
          </Link>
          <Link className="button button-secondary" to="/document-upload">
            Upload a document
          </Link>
        </div>
      </section>
    );
  }

  return (
    <section>
      <header className="page-intro">
        <p className="eyebrow">Model output</p>
        <h1 className="page-title">Analysis Results</h1>
        <p className="page-description">
          Review the individual sentence-level RoBERTa predictions. Rule-based
          results remain separate on each sentence.
        </p>
      </header>
      <AnalysisResults result={analysisResult} />
    </section>
  );
}

function NotFoundPage() {
  return (
    <section className="empty-state">
      <p className="eyebrow">Page not found</p>
      <h1 className="page-title">This route does not exist</h1>
      <Link className="button button-primary" to="/">
        Return home
      </Link>
    </section>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<AppLayout />}>
          <Route index element={<HomePage />} />
          <Route
            path="text-analysis"
            element={<AnalysisWorkspace mode="text" />}
          />
          <Route
            path="document-upload"
            element={<AnalysisWorkspace mode="file" />}
          />
          <Route path="results" element={<ResultsPage />} />
          <Route path="label-guide" element={<LabelGuide />} />
          <Route path="*" element={<NotFoundPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
