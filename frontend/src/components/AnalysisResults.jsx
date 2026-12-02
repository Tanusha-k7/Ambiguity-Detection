import SentenceResult from "./SentenceResult";

export default function AnalysisResults({ result }) {
  return (
    <section className="results-section" id="sentence-results">
      <h2 className="section-header">Sentence-level predictions</h2>
      <div className="results-list">
        {result.results.map((prediction, index) => (
          <SentenceResult
            key={`${index}-${prediction.sentence}`}
            result={prediction}
            index={index}
          />
        ))}
      </div>
    </section>
  );
}
