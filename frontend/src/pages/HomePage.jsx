import { Link, useOutletContext } from "react-router-dom";
import Hero from "../components/Hero";

const DESTINATIONS = [
  {
    to: "/text-analysis",
    number: "01",
    title: "Text Analysis",
    description: "Paste one or more requirements for sentence-level results.",
    action: "Analyze text",
  },
  {
    to: "/document-upload",
    number: "02",
    title: "Document Upload",
    description: "Submit TXT or PDF SRS documents for extraction and analysis.",
    action: "Upload a document",
  },
  {
    to: "/results",
    number: "03",
    title: "Analysis Results",
    description: "Review individual predictions, confidence, and details.",
    action: "View latest results",
  },
  {
    to: "/label-guide",
    number: "04",
    title: "Label Guide",
    description: "Understand the six labels with short illustrative examples.",
    action: "Explore labels",
  },
];

export default function HomePage() {
  const { analysisResult } = useOutletContext();

  return (
    <div className="home-page">
      <Hero />
      <section className="home-overview">
        <div>
          <p className="eyebrow">Requirements quality workspace</p>
          <h2>Turn unclear requirements into actionable insight.</h2>
          <p>
            Review RoBERTa classifications and heuristic signals side by side.
            Model predictions and rule-based observations are always labelled
            separately.
          </p>
        </div>
        <div className="overview-stats" aria-label="Project capabilities">
          <div>
            <strong>06</strong>
            <span>classification labels</span>
          </div>
          <div>
            <strong>02</strong>
            <span>document formats</span>
          </div>
          <div>
            <strong>{analysisResult?.analyzed_sentences ?? "—"}</strong>
            <span>sentences in latest analysis</span>
          </div>
        </div>
      </section>

      <section className="destination-section">
        <div className="section-heading-row">
          <div>
            <p className="eyebrow">Workspace</p>
            <h2>Choose where to begin</h2>
          </div>
        </div>
        <div className="destination-grid">
          {DESTINATIONS.map((destination) => (
            <Link
              className="destination-card"
              to={destination.to}
              key={destination.to}
            >
              <span className="destination-number">{destination.number}</span>
              <h3>{destination.title}</h3>
              <p>{destination.description}</p>
              <span className="destination-action">
                {destination.action} <span aria-hidden="true">→</span>
              </span>
            </Link>
          ))}
        </div>
      </section>
    </div>
  );
}
